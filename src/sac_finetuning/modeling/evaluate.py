import json
import os
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List

import click
import torch
from gradio_client import Client
from omegaconf import OmegaConf
from tqdm import tqdm
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    LogitsProcessor,
    StoppingCriteria,
    StoppingCriteriaList,
)

from sac_finetuning.data_analysis.evaluator import Evaluator
from sac_finetuning.data_analysis.utils import init_logger
from sac_finetuning.modeling.utils import seed_everything

DEVICE = "mps" if not torch.cuda.is_available() else "cuda"
logger = init_logger(__name__)


class EndOfText(LogitsProcessor):
    """"""

    def __init__(self, base_len: int, eos_token_id: int, stop_token_ids: List[int]):
        """"""
        super().__init__()

        self.base_len = base_len
        self.stop_token_ids = stop_token_ids
        self.eos_token_id = eos_token_id

    def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor) -> torch.FloatTensor:
        """"""
        batch_size, seq_len = input_ids.size()

        if seq_len > self.base_len:
            for i in range(batch_size):
                subsequence_tensor = (
                    torch.tensor(self.stop_token_ids).unsqueeze(0).to(device=DEVICE)
                )
                stop_sequence = input_ids[i, -len(self.stop_token_ids) :]

                if (stop_sequence == subsequence_tensor).all(dim=1).any():
                    forced_eos = torch.full_like(scores[i], -float("inf"))
                    forced_eos[self.eos_token_id] = float("inf")
                    scores[i] = forced_eos

        scores[scores == float("-inf")] = torch.finfo(scores.dtype).min

        return scores


class StopOnTokens(
    StoppingCriteria
):  # this will be changed when the trained model have the right eos
    """Generation Stopping criteria."""

    def __init__(self, stop_token_ids: List[int]):
        """"""
        super().__init__()
        self.stop_token_ids = stop_token_ids

    def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor, **kwargs) -> bool:  # NOQA
        """"""
        # print(input_ids)
        return all([
            set(self.stop_token_ids).issubset(set(input_ids[i].cpu().tolist()))
            for i in range(input_ids.shape[0])
        ])


def generate_from_batches(
    batched_inputs: List[List[Dict[str, Any]]],
    model: AutoModelForCausalLM,
    tokenizer: AutoTokenizer,
    extracted: Dict[str, Any],
    prediction_file: str,
    stop_token_ids: List[str],
    n_beams: int,
):
    """Generate the model prediction from batches."""
    for batch in tqdm(batched_inputs, desc="Predicting procedures"):
        outputs = model.generate(
            **tokenizer(
                [b["input"] for b in batch],
                return_tensors="pt",
                padding="longest",
            ).to(DEVICE),
            repetition_penalty=1.1,
            max_new_tokens=2048,
            num_beams=n_beams,
            stopping_criteria=StoppingCriteriaList([StopOnTokens(stop_token_ids)]),
            # eos_token_id=stop_token_id,
            logits_processor=[EndOfText(base_len=5, eos_token_id=0, stop_token_ids=stop_token_ids)],
        )

        outputs = tokenizer.batch_decode(outputs, skip_special_tokens=True)
        for o in range(len(outputs)):
            extracted[batch[o]["journal"]][batch[o]["paper"]].append({
                "is_SAC": True,
                "experimental": True,
                "sac_info": [
                    {
                        **{
                            k: batch[o][k]
                            for k in batch[o]
                            if k not in ["paper", "journal", "input", "output"]
                        },
                        "synthesis_procedure": outputs[o]
                        .replace(
                            batch[o]["input"],
                            "",
                        )
                        .replace("<|endoftext|>", "")
                        .replace("<|endoftext", "")
                        .replace("<|endoftext|", ""),
                    }
                ],
            })
            with Path.open(
                prediction_file,
                "w",
            ) as f:
                json.dump(extracted, f, indent=4)

        with Path.open(
            prediction_file,
            "w",
        ) as f:
            json.dump(extracted, f, indent=4)

    return extracted


def input_to_ground(inputs: List[Dict[str, str]]):
    """Make a dictionary to easy retrieve the prediction."""
    ground = {}
    for inp in inputs:
        if inp["journal"] not in ground:
            ground[inp["journal"]] = {}
        if inp["paper"] not in ground[inp["journal"]]:
            ground[inp["journal"]][inp["paper"]] = {}
        ground[inp["journal"]][inp["paper"]][inp["atom"]] = inp["output"]
    return ground


def standardise_procedure(
    extracted_vs_ground: Dict[str, Any], prediction_key: str
) -> Dict[str, Any]:
    """retrive standard procedure from the raw text."""
    client = Client("http://0.0.0.0:7860/")
    action = defaultdict(dict)
    for journal in extracted_vs_ground:
        for paper in tqdm(extracted_vs_ground[journal], leave=False):
            action[journal][paper] = []
            for d in extracted_vs_ground[journal][paper]:
                extracted_standard = (
                    client.predict(
                        "Heterogenous SAC model (ACE)",
                        d[prediction_key],
                        False,
                        api_name="/predict",
                    )
                    .replace("<ol>", "")
                    .replace("</ol>", "")
                    .replace("<li>", "")
                    .replace("</li>", ", ")
                    .replace("INVALIDACTION, ", "")
                    .replace("NOACTION, ", "")
                )
                ground_truth_standard = (
                    client.predict(
                        "Heterogenous SAC model (ACE)",
                        d["ground_truth"],
                        False,
                        api_name="/predict",
                    )
                    .replace("<ol>", "")
                    .replace("</ol>", "")
                    .replace("<li>", "")
                    .replace("</li>", ", ")
                    .replace("INVALIDACTION, ", "")
                    .replace("NOACTION, ", "")
                )

                action[journal][paper].append({
                    **{k: v for k, v in d if k not in [prediction_key, "ground_truth"]},
                    prediction_key: extracted_standard,
                    "ground_truth": ground_truth_standard,
                })

    return action


@click.command()
@click.option(
    "--configuration_path",
    help="path to the yaml file defining the pipeline to be executed",
    required=True,
    type=click.Path(path_type=Path, exists=True),
)
def main(configuration_path: Path):
    """Evaluate model answers."""
    config = OmegaConf.load(configuration_path)
    evaluation_config = config["evaluation"]
    # extract through the model
    extract_version = evaluation_config["extract_version"]

    logger.info("Evaluating Prediction from pretrained_model")
    logger.info(f"Predicting using device: {DEVICE}...")

    # m = PeftModel.from_pretrained(m, evaluation_config["finetuned_model"])
    # m = m.merge_and_unload()

    extracted = defaultdict(dict)

    system = "<|system|>\nYou are a helpful assistant. Given the following information, provide the user with a procedure to synthesise a Single Atom Catalyst (SAC).\n"

    test_set = []
    with Path.open(evaluation_config["test_set"], "r") as f:
        file_lists = f.readlines()
        for j in file_lists:
            test_set.append(json.loads(j))

    inputs = []

    for test in test_set:
        i = "<|user|>\n"
        for info in evaluation_config["info_to_add"]:
            i += f"{info.replace('_', ' ').title()}: {test[info]}\n"
        i += "<|procedure|>\n<|assistant|>\n"

        o = (
            f"```json\n{test[evaluation_config['output']]}\n```\n"
            if isinstance(test[evaluation_config["output"]], dict)
            else test[evaluation_config["output"]]
        )

        inputs.append({"input": i, "output": o, **test})

    logger.info(f"Evaluating {len(inputs)} inputs.")

    ground = input_to_ground(inputs)

    for inp in inputs:
        extracted[inp["journal"]][inp["paper"]] = []

    batch_size = evaluation_config["batch_size"]

    batched_inputs = [inputs[i : i + batch_size] for i in range(0, len(inputs), batch_size)]

    prediction_file = f"{evaluation_config['prediction_path']}/v{extract_version}/{evaluation_config['identifier']}/prediction/{Path(evaluation_config['base_model']).name}_prediction.json"

    if not Path(prediction_file).parent.exists():
        Path(prediction_file).parent.mkdir(parents=True)

    if not Path(prediction_file).exists():
        logger.info("No prediction found")

        m = AutoModelForCausalLM.from_pretrained(
            evaluation_config["base_model"], torch_dtype=torch.bfloat16
        )
        if "finetuned_model" in evaluation_config:
            m.load_adapter(evaluation_config["finetuned_model"])
        m.eval()
        m = m.to(DEVICE)
        tok = AutoTokenizer.from_pretrained(evaluation_config["base_model"])

        stop_tokens_ids = tok("<|endoftext|>")["input_ids"][1:]

        extracted = generate_from_batches(
            batched_inputs=batched_inputs,
            model=m,
            tokenizer=tok,
            extracted=extracted,
            prediction_file=prediction_file,
            stop_token_ids=stop_tokens_ids,
            n_beams=evaluation_config["n_beams"],
        )
    else:
        logger.info(f"Prediction found at {prediction_file}")
        with Path.open(prediction_file, "r") as f:
            extracted = json.load(f)

    extracted_vs_ground = defaultdict(dict)

    ## get extracted_vs_ground
    count = 0
    for journal in extracted:
        for paper in extracted[journal]:
            extracted_vs_ground[journal][paper] = []
            for infos in extracted[journal][paper]:
                for info in infos["sac_info"]:
                    i = ""
                    for inf in evaluation_config["info_to_add"]:
                        i += f"{inf.replace('_', ' ').title()}: {info[inf]}\n"
                    sac_id = ""
                    for inf in info:
                        if inf not in ["synthesis_procedure", "info"]:
                            sac_id += f"{inf.replace('_', ' ').title()}: {info[inf]}\n"

                    extracted_vs_ground[journal][paper].append({
                        "id": count,
                        "sac_id": sac_id,
                        "input": f"{system}<|user|>\n{i}\n",
                        evaluation_config["predicted_key"]: info["synthesis_procedure"],
                        "ground_truth": ground[journal][paper][info["atom"]],
                    })
                    count += 1
    results = {}
    if evaluation_config["llm_as_judge_config"]:
        evaluation_config["llm_as_judge_config"]["llm_judging_path"] = (
            f"{evaluation_config['llm_as_judge_config']['llm_judging_path']}/v{extract_version}/{evaluation_config['identifier']}/prediction"
        )
    key = None
    try:
        key = os.environ["RITS_API_KEY"]
    except KeyError:
        key = None

    evaluator = Evaluator(
        extract_version=extract_version,
        embedding_model=evaluation_config["embedding_model"],
        predicted_key=evaluation_config["predicted_key"],
        **evaluation_config["llm_as_judge_config"]
        if evaluation_config["llm_as_judge_config"]
        else {},
        api_key=key,
    )

    gt_path = f"{evaluation_config['prediction_path']}/v{extract_version}/{evaluation_config['identifier']}/ground_truth/{evaluation_config['predicted_key']}_vs_gt.json"

    if not Path(gt_path).parent.exists():
        Path(gt_path).parent.mkdir(parents=True)
    with Path.open(
        gt_path,
        "w",
    ) as f:
        json.dump(extracted_vs_ground, f, indent=4)

    results["not_action"] = evaluator.evaluate(
        return_dataframe=evaluation_config["return_dataframe"],
        extracted_vs_ground=extracted_vs_ground,
    )

    if evaluation_config["standardise"]:
        # get the standard
        action_ground_truth_path = f"{evaluation_config['prediction_path']}/v{extract_version}/{evaluation_config['identifier']}/ground_truth/action_{evaluation_config['predicted_key']}_vs_gt.json"

        try:
            with Path.open(
                action_ground_truth_path,
                "r",
            ) as f:
                standard_extracted_vs_ground = json.load(f)
            logger.info(f"Loaded action procedure from: {action_ground_truth_path}")
        except:  # NOQA
            logger.info("Standardising...")
            standard_extracted_vs_ground = standardise_procedure(
                extracted_vs_ground=extracted_vs_ground,
                prediction_key=evaluation_config["prediction_key"],
            )
            if not Path(action_ground_truth_path).parent.exists():
                Path(action_ground_truth_path).parent.mkdir(parents=True)
            with Path.open(
                action_ground_truth_path,
                "w",
            ) as f:
                json.dump(standard_extracted_vs_ground, f, indent=4)

        standard = standard_extracted_vs_ground

        results["action"] = evaluator.evaluate(
            return_dataframe=evaluation_config["return_dataframe"],
            extracted_vs_ground=standard,
        )

    result_path = f"{evaluation_config['prediction_path']}/v{extract_version}/{evaluation_config['identifier']}/results/{evaluation_config['predicted_key']}_result.json"
    if not Path(result_path).parent.exists():
        Path(result_path).parent.mkdir(parents=True)
    with Path.open(result_path, "w") as f:
        json.dump(results, f, indent=4)


if __name__ == "__main__":
    seed_everything(42)
    main()
