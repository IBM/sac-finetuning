import json
import os
import re
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List

import click
import pandas as pd
import torch
from gradio_client import Client
from omegaconf import OmegaConf
from tqdm import tqdm

from sac_finetuning.data_analysis.evaluator import Evaluator
from sac_finetuning.data_analysis.run_utils import extract_info, get_parsed_docs
from sac_finetuning.data_analysis.utils import init_logger

DEVICE = "mps" if not torch.cuda.is_available() else "cuda"
logger = init_logger(__name__)


def tune_set(extracted_vs_ground: Dict[str, Any], tune_paper_subset: List[str]):
    """Return a subset of the test set use to tune the extraction."""
    logger.info(
        f"Size of the entire set: {sum([len(extracted_vs_ground[journal]) for journal in extracted_vs_ground])}"
    )
    tune_extracted = defaultdict(dict)
    for journal in extracted_vs_ground:
        for paper in extracted_vs_ground[journal]:
            if paper in tune_paper_subset:
                tune_extracted[journal][paper] = extracted_vs_ground[journal][paper]
    logger.info(
        f"Size of the tune test set: {sum([len(tune_extracted[journal]) for journal in extracted_vs_ground])}"
    )

    return tune_extracted


def get_paper_to_evaluate(ground_truth: pd.DataFrame, paper_folder: str) -> List[Path]:
    """Get the list of paper to convert."""
    files: List[Path] = []
    titles = ground_truth["title"].values
    dois = []
    if "DOI" in ground_truth:
        dois = [
            doi.lower().replace("/", "_")
            for doi in ground_truth["DOI"].values
            if isinstance(doi, str)
        ]
    for journal in Path(paper_folder).iterdir():
        if journal.is_dir():
            for paper in Path(journal).iterdir():
                paper_name = paper.name.replace(".md", "")
                if paper_name in titles or paper_name in dois:
                    files.append(paper)
    return files


def get_extracted_vs_ground(
    extracted: Dict[str, Dict[str, str]],
    ground_truth: pd.DataFrame,
    predicted_key: str,
    save_file: str,
    info_to_add: List[str],
):
    """Create a dictionary with the extracted information vs the gorund truth information."""
    # if Path(save_file).exists():
    #     with Path.open(save_file, "r") as f:
    #         return json.load(f)
    ground_truth = ground_truth.fillna("")
    extracted_vs_ground = defaultdict(dict)
    for journal in extracted:
        for paper in extracted[journal]:
            extracted_infos = extracted[journal][paper]
            extracted_vs_ground[journal][paper] = []
            for info in extracted_infos["sac_info"]:
                x = ""
                for inf in info_to_add:
                    x += f"{inf.replace('_', ' ').title()}: {info[inf]}\n"
                i = {}
                i["input"] = x
                for key in info:
                    if key not in ground_truth.columns:
                        continue
                    if key not in ["atom", "support_material", "synthesis_procedure"]:
                        i[key] = info[key]
                        gt_key = ground_truth[
                            (ground_truth["DOI"] == paper.replace("_", "/"))
                            | (ground_truth["title"] == paper)
                        ][key].values[0]
                        i[f"ground_truth_{key}"] = gt_key
                    elif key == "synthesis_procedure":
                        i[predicted_key] = re.sub(" +", " ", info[key])
                        i["ground_truth"] = re.sub(
                            " +",
                            " ",
                            ground_truth[
                                (ground_truth["DOI"] == paper.replace("_", "/"))
                                | (ground_truth["title"] == paper)
                            ][key].values[0],
                        )
                extracted_vs_ground[journal][paper].append(i)

    if not Path(save_file).parent.exists():
        Path(save_file).parent.mkdir(parents=True)

    with Path.open(save_file, "w") as f:
        json.dump(extracted_vs_ground, f, indent=4)

    return extracted_vs_ground


def standardise_procedure(
    extracted_vs_ground: Dict[str, Any], predicted_key: str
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
                        d[predicted_key],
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
                    **{k: v for k, v in d if k not in [predicted_key, "ground_truth"]},
                    predicted_key: extracted_standard,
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
@click.option(
    "--extract_version",
    help="version of the extraction data",
    required=True,
    type=str,
)
@click.option(
    "--tune",
    help="whether to tune the extraction or not. If true half of the test set will be evaluated, otherwise the other half.",
    is_flag=True,
)
def main(configuration_path: Path, extract_version: str, tune: bool):
    """
    Convert papers to md and extract informations.
    """

    # if cache:
    #     answer = ask_for_answer(
    #         f"Cache is set to {cache}\nDo you want to continue with this setting? Yes or No",
    #         ["Yes", "No"],
    #     )
    #     if answer == "No":
    #         cache = not cache

    config = OmegaConf.load(configuration_path)

    converter_config = OmegaConf.to_container(config["converter"], resolve=True)
    extractor_config = OmegaConf.to_container(config["extractor"], resolve=True)
    evaluation_config = OmegaConf.to_container(config["evaluation"], resolve=True)

    save_dir = converter_config["save_dir"]
    save_on_processing = converter_config["save_on_processing"]

    ground_truth = pd.read_csv(
        f"{evaluation_config['ground_truth']}/ground_truth.csv", encoding="ISO-8859-1"
    )

    files = get_paper_to_evaluate(
        ground_truth=ground_truth,
        paper_folder=f"{converter_config['save_dir']}/clean/markdown",
    )

    if files == []:
        logger.info("No PDF found for the annotations. Using the paragraph as the papers.")
        docs = {"unkwown": {}}
        titles = ground_truth["title"].values
        paragraphs = ground_truth["synthesis_procedure"].values
        for i in range(len(ground_truth)):
            if titles[i] in docs["unkwown"]:
                docs["unkwown"][titles[i]] += paragraphs[i]
            else:
                docs["unkwown"][titles[i]] = paragraphs[i]
    else:
        logger.info("PDFs found for the annotations.")
        docs = get_parsed_docs(
            files=files,
            save_dir=save_dir,
            save_on_processing=save_on_processing,
        )

    num_paper = sum([len(docs[journal].keys()) for journal in docs])
    logger.info(f"Number of paper to evaluate: {num_paper}")
    logger.info(f"Evaluating Extraction version {extract_version}.")

    # check if the file we want to parse and extract are already extracted, if so get an extracted dict from it, otherwise extract to the evaluation folder
    if Path(f"{extractor_config['save_dir']}/v{extract_version}/extracted.json").exists():
        logger.info(
            f"Extraction found at: {extractor_config['save_dir']}/v{extract_version}/extracted.json"
        )
        with Path.open(
            f"{extractor_config['save_dir']}/v{extract_version}/extracted.json", "r"
        ) as f:
            extracted = json.load(f)
            logger.info("Loaded extraction data.")
    else:
        logger.info(
            f"No extracted data found at {extractor_config['save_dir']}/v{extract_version}/extracted.json. Extracting..."
        )
        extracted = extract_info(docs=docs, extract_version=extract_version, **extractor_config)

    papers = [file.name.replace(".md", "") for file in files]

    extracted_vs_ground = get_extracted_vs_ground(
        extracted=extracted,
        ground_truth=ground_truth,
        save_file=f"{extractor_config['save_dir']}/v{extract_version}/extracted_vs_ground.json",
        predicted_key=evaluation_config["predicted_key"],
        info_to_add=evaluation_config["info_to_add"],
        # cache=cache,
    )

    results = {}

    if evaluation_config["llm_as_judge_config"]:
        evaluation_config["llm_as_judge_config"]["llm_judging_path"] = (
            f"{evaluation_config['llm_as_judge_config']['llm_judging_path']}/v{extract_version}/judge"
        )

    # evaluation without standardising
    logger.info("Evaluation without standardising.")
    evaluator = Evaluator(
        extract_version=extract_version,
        embedding_model=evaluation_config["embedding_model"],
        predicted_key=evaluation_config["predicted_key"],
        **evaluation_config["llm_as_judge_config"]
        if evaluation_config["llm_as_judge_config"]
        else {},
        api_key=os.environ["RITS_API_KEY"],
    )
    if tune:
        tune_paper_subset = sorted(
            papers[: max(int(len(papers) * evaluation_config["tune_percentage"]), 1)]
        )
    else:
        tune_paper_subset = sorted(
            papers[int(len(papers) * evaluation_config["tune_percentage"]) :]
        )

    # tune_paper_subset = sorted(papers[: int(len(papers) * evaluation_config["tune_percentage"])])

    not_action = tune_set(extracted_vs_ground, tune_paper_subset)

    results["not_action"] = evaluator.evaluate(
        return_dataframe=evaluation_config["return_dataframe"],
        extracted_vs_ground=not_action,
    )

    if evaluation_config["standardise"]:
        # evaluation standardising the procedure
        logger.info("Evaluation after standardising.")

        # get the standard
        action_ground_truth_path = f"{evaluation_config['ground_truth']}/extract_vs_gt/v{extract_version}/action_ground_truth_extraction.json"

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
                predicted_key=evaluation_config["predicted_key"],
            )
            with Path.open(
                action_ground_truth_path,
                "w",
            ) as f:
                json.dump(standard_extracted_vs_ground, f, indent=4)

        action = tune_set(standard_extracted_vs_ground, tune_paper_subset)

        results["action"] = evaluator.evaluate(
            return_dataframe=evaluation_config["return_dataframe"],
            extracted_vs_ground=action,
        )

    # save result
    mode = "validation_tune_mode" if tune else "test_mode"

    result_path = f"{evaluation_config['eval_dir']}/extracted/v{extract_version}/result_extraction_{mode}.json"
    if not Path(result_path).parent.exists():
        Path(result_path).parent.mkdir(parents=True)
    with Path.open(result_path, "w") as f:
        json.dump(results, f, indent=4)


if __name__ == "__main__":
    main()
