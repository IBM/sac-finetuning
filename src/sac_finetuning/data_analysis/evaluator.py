import asyncio
import dataclasses
import json
import re
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Coroutine, Dict, List, Tuple, Union

import backoff
import numpy as np
import pandas as pd
import torch
from bert_score import score
from langchain_core.output_parsers.pydantic import PydanticOutputParser
from langchain_core.prompts import PromptTemplate
from langchain_core.runnables.base import RunnableSerializable
from langchain_openai import ChatOpenAI
from Levenshtein import ratio
from nltk.translate.bleu_score import sentence_bleu
from sklearn.metrics import precision_score, recall_score
from sklearn.metrics.pairwise import cosine_similarity
from tqdm import tqdm
from transformers import pipeline

from sac_finetuning.data_analysis.llm_response_interfaces.interfaces import PredictionScore
from sac_finetuning.data_analysis.utils import JsonRepair, init_logger

DEVICE = "mps" if not torch.cuda.is_available() else "cuda"


@dataclass
class EvaluationResult:
    """Result of the evaluation"""

    # exact_match: float
    mean_levenshtein_dist: float
    mean_levenshtein_sim: float
    mean_blue_score: float
    # mean_cosine_similariy: float
    # bert_scores: Dict[str, float]
    labeling_scores: Dict[str, Dict[str, float]]
    num_samples: int
    mean_len_diff: int
    llm_judge_score: float

    def to_json(self, include_null=False) -> dict:
        """Converts this to json.

        Args:
            include_null (bool, optional): Whether null values are included. Defaults to False.

        Returns:
            dict: Json dictionary
        """
        return dataclasses.asdict(
            self,
            dict_factory=lambda fields: {
                key: value for (key, value) in fields if value is not None or include_null
            },
        )


@dataclass
class Evaluator:
    """Class that evaluates the extractions against the ground truth.

    Attributes
    ----------

    embeddings_file_path: str
        The file path of the pre computed embeddings, if exists.
    embeddings: Dict[str, Dict[str, List[float]]]
        The embedded dictionary, default is None.

    Methods
    -------

    dataframe_to_dict()
        Return a dict from an embeddings dataframe.
    dict_to_dataframe()
        Return a dataframe from an embeddings dict.
    get_embeddings()
        Computes the embeddings for the retrieved and ground truth procedures.
    exact_match()
        Computes the percentage of paragraph exactly retrieved.
    levenshtein()
        Get the levenshtein similarity between the extracted and ground truth procedures.
    cosine_similarity()
        Get the cosine similarity between the representations of the extracted and ground truth procedures.
    """

    extract_version: str
    embedding_model: str
    predicted_key: str = "extracted"

    # llm as judge
    llm_name: str = None
    base_url: str = None
    api_key: str = None
    prompt: str = None

    llm_judging_path: str = None
    temperature: float = 0
    seed: int = 42
    timeout: int = 400
    max_concurrency: int = 128

    def __post_init__(self):
        """Initialise logger"""
        self.logger = init_logger(__name__)

        if self.llm_name is not None and self.api_key is not None:
            self.llm = ChatOpenAI(
                api_key=self.api_key,
                model=self.llm_name,
                base_url=self.base_url,
                temperature=self.temperature,
                seed=self.seed,
                default_headers={"RITS_API_KEY": self.api_key},  # needed for RITS authentication
            )

            parser = PydanticOutputParser(pydantic_object=PredictionScore)
            prompt = PromptTemplate(
                template="Answer the user query.\n" + self.prompt,
                input_variables=["ground_truth", self.predicted_key],
                partial_variables={"format_instructions": parser.get_format_instructions()},
            )

            self.chain = prompt | self.llm | JsonRepair | parser

            self.__file_lock = asyncio.Lock()
            self.semaphore = asyncio.Semaphore(self.max_concurrency)

            self.llm_judging = defaultdict(dict)

    def dataframe_to_dict(self, df: pd.DataFrame) -> Dict[str, Any]:
        """Return a dict from an embeddings dataframe."""
        data = defaultdict(dict)
        for journal in df["journal"].unique():
            journal_df = df[df["journal"] == journal]
            for paper in journal_df["paper"].unique():
                paper_df = journal_df[journal_df["paper"] == paper]
                num_extracted = len(paper_df)
                data[journal][paper] = []
                for i in range(num_extracted):
                    row = paper_df.iloc[i]
                    data[journal][paper].append({
                        "extracted": row[self.predicted_key],
                        "ground_truth": row["ground_truth"],
                        "extracted_embedding": row[f"{self.predicted_key}_embedding"],
                        "ground_truth_embedding": row["ground_truth_embedding"],
                    })
        return data

    @staticmethod
    def dict_to_dataframe(data: Dict[str, Any]) -> pd.DataFrame:
        """Return a dataframe from an embeddings dict."""
        df = pd.DataFrame()
        for journal in data:
            for paper in data[journal]:
                for el in data[journal][paper]:
                    df = pd.concat([df, pd.DataFrame({"journal": journal, "paper": paper, **el})])
        return df

    @staticmethod
    def preprocess_text(text: str):
        """remove extra space and new lines."""
        return re.sub(" +", " ", text.lower().strip()).replace("\n", "")

    def get_embeddings(
        self,
        data: Dict[str, Any],
        batch_size: int = 16,
        return_dataframe: bool = False,
    ) -> Union[Dict[str, Dict[str, int]], pd.DataFrame]:
        """Computes the embeddings for the retrieved and ground truth procedures.

        Parameters
        ----------

        data : Dict[str, Any]
            Dictionary containing the procedures.
        embedding_model: : str
            The hugginface embedding_model used for feature extraction.
        cache : bool = False
            Whether to use precomputed embeddings or compute from scratch.
        return_dataframe : bool = False
            Whether to use return a `DataFrame` instead of a `Dict[str, Dict[str, int]]`.

        Returns
        -------

        Union[Dict[str, Dict[str, int]], pd.DataFrame]
            A `DataFrame` or a `Dict[str, Dict[str, int]]` containing the embeddings.

        """

        feature_extraction = pipeline(
            "feature-extraction",
            embedding_model=self.embedding_model,
            tokenizer=self.embedding_model,
            device=DEVICE,
        )

        self.embeddings = defaultdict(dict)

        journal_paper = []
        extracted_list = []
        ground_list = []
        for journal in tqdm(data, desc="Journals", leave=False):
            for paper in tqdm(data[journal], desc="Generating embeddings", leave=False):
                self.embeddings[journal][paper] = []
                for res in data[journal][paper]:
                    journal_paper.append((journal, paper))
                    extracted_list.append(self.preprocess_text(res[self.predicted_key]))
                    ground_list.append(self.preprocess_text(res["ground_truth"]))

        journal_paper_batch = [
            journal_paper[i : i + batch_size] for i in range(0, len(journal_paper), batch_size)
        ]
        extracted_batch = [
            extracted_list[i : i + batch_size] for i in range(0, len(extracted_list), batch_size)
        ]
        ground_batch = [
            ground_list[i : i + batch_size] for i in range(0, len(ground_list), batch_size)
        ]

        for i in tqdm(range(len(journal_paper_batch)), desc="Extracting embeddings..."):
            embedd_extracted = feature_extraction(extracted_batch[i])
            embedd_ground = feature_extraction(ground_batch[i])

            for j in range(len(embedd_extracted)):
                self.embeddings[journal_paper_batch[i][j][0]][journal_paper_batch[i][j][1]].append({
                    self.predicted_key: extracted_batch[i][j],
                    "ground_truth": ground_batch[i][j],
                    f"{self.predicted_key}_embedding": torch.tensor(embedd_extracted[j])
                    .mean(dim=1)[0]
                    .cpu()
                    .tolist(),
                    "ground_truth_embedding": torch.tensor(embedd_ground[j])
                    .mean(dim=1)[0]
                    .cpu()
                    .tolist(),
                })

        embedding_dataframe = self.dict_to_dataframe(self.embeddings)

        if return_dataframe:
            return embedding_dataframe

        return self.embeddings

    def exact_match(self, data: Dict[str, Any]) -> float:
        """Computes the percentage of paragraph exactly retrieved."""
        exact = 0
        total = 0
        for journal in data:
            for paper in data[journal]:
                for extraction in data[journal][paper]:
                    if self.preprocess_text(extraction["ground_truth"]) == self.preprocess_text(
                        extraction[self.predicted_key]
                    ):
                        exact += 1
                    total += 1
        return round(exact / total, 3)

    def levenshtein(
        self, data: Dict[str, Any], aggregate: str = "mean"
    ) -> Union[Dict[str, Dict[str, float]], float]:
        """Get the levenshtein similarity between the extracted and ground truth procedures.

        Parameters
        ----------
        data : Dict[str, Any]
            Dictionary containing the procedures.
        aggregate : str
            How to aggregate the result. If "mean", the mean levenshtein similarity is returned, if None the entire dictionary of similarities is returned. Default is None.

        Returns
        -------
        Union[Dict[str, Dict[str, float]], float]
            The entire dictionary of similarities of the mean cosine similarity.
        """
        lev = defaultdict(dict)
        for journal in data:
            for paper in data[journal]:
                lev[journal][paper] = []
                for extraction in data[journal][paper]:
                    lev[journal][paper].append(
                        1
                        - ratio(
                            self.preprocess_text(extraction["ground_truth"]),
                            self.preprocess_text(extraction[self.predicted_key]),
                        )
                    )
        match aggregate:
            case "mean":
                lev_value = 0
                total = 0
                for journal in lev:
                    for paper in lev[journal]:
                        for lev_val in lev[journal][paper]:
                            lev_value += lev_val
                            total += 1
                return round(lev_value / total, 4)
            case None:
                return lev

    def len_difference(self, data: Dict[str, Any]) -> float:
        """Return the average len diffference between the predicted and the ground_truth."""
        mean_len = 0
        total = 0
        for journal in data:
            for paper in data[journal]:
                for extraction in data[journal][paper]:
                    extr = self.preprocess_text(extraction[self.predicted_key])
                    ground = self.preprocess_text(extraction["ground_truth"])
                    if len(ground) != 0:
                        mean_len += (len(extr) - len(ground)) / len(ground)
                    total += 1
        return mean_len / total

    def labeling_score(self, data: Dict[str, Any]) -> Dict[str, float]:
        """Return the labeling_score the predicted and the ground_truth."""

        field_dict_pred = defaultdict(list)
        field_dict_ground = defaultdict(list)
        for journal in data:
            for paper in data[journal]:
                for extraction in data[journal][paper]:
                    for field in extraction:
                        if (
                            field
                            not in [self.predicted_key, "ground_truth", "input", "id", "sac_id"]
                            and "ground_truth" not in field
                            and extraction[f"ground_truth_{field}"] != ""
                        ):
                            extr = self.preprocess_text(extraction[field])
                            ground = self.preprocess_text(extraction[f"ground_truth_{field}"])

                            field_dict_pred[field].append(extr)
                            field_dict_ground[field].append(ground)

        return_dict = {}
        for f in field_dict_pred.keys():
            return_dict[f] = {"recall": {}, "precision": {}}
            labels = np.unique(field_dict_ground[f] + field_dict_pred[f])
            recalls = recall_score(
                field_dict_ground[f], field_dict_pred[f], average=None, zero_division=0.0
            )
            precisions = precision_score(
                field_dict_ground[f], field_dict_pred[f], average=None, zero_division=0.0
            )

            for i, label in enumerate(labels):
                return_dict[f]["recall"][label] = recalls[i]
                return_dict[f]["precision"][label] = precisions[i]

        return return_dict

    def blue_score(
        self, data: Dict[str, Any], aggregate: str = "mean"
    ) -> Union[Dict[str, Dict[str, float]], float]:
        """Get the blue_score between the extracted and ground truth procedures.

        Parameters
        ----------
        data : Dict[str, Any]
            Dictionary containing the procedures.
        aggregate : str
            How to aggregate the result. If "mean", the blue_score is returned, if None the entire dictionary of scores is returned. Default is None.

        Returns
        -------
        Union[Dict[str, Dict[str, float]], float]
            The entire dictionary of scores of the mean blue scores.
        """
        bs = defaultdict(dict)
        for journal in data:
            for paper in data[journal]:
                bs[journal][paper] = []
                for extraction in data[journal][paper]:
                    bs[journal][paper].append(
                        sentence_bleu([extraction["ground_truth"]], extraction[self.predicted_key])
                    )

        match aggregate:
            case "mean":
                bs_value = 0
                total = 0
                for journal in bs:
                    for paper in bs[journal]:
                        for bs_val in bs[journal][paper]:
                            bs_value += bs_val
                            total += 1
                return round(bs_value / total, 3)
            case None:
                return bs

    def cosine_similarity(
        self, embeddings: Dict[str, Any], aggregate: str = "mean"
    ) -> Union[Dict[str, Dict[str, int]], float]:
        """Get the cosine similarity between the representations of the extracted and ground truth procedures.

        Parameters
        ----------
        embeddings : Dict[str, Any]
            Dictionary containing the embeddings.
        aggregate : str
            How to aggregate the result. If "mean", the mean cosine similarity is returned, if None the entire dictionary of similarities is returned. Default is None.

        Returns
        -------
        Union[Dict[str, Dict[str, int]], float]
            The entire dictionary of similarities of the mean cosine similarity.
        """
        similarities = defaultdict(dict)
        for journal in embeddings:
            for paper in embeddings[journal]:
                similarities[journal][paper] = []
                for extraction in embeddings[journal][paper]:
                    similarities[journal][paper].append(
                        cosine_similarity(
                            [extraction["ground_truth_embedding"]],
                            [extraction[f"{self.predicted_key}_embedding"]],
                        )[0][0]
                    )
        match aggregate:
            case "mean":
                cos_value = 0
                total = 0
                for journal in similarities:
                    for paper in similarities[journal]:
                        for cos_val in similarities[journal][paper]:
                            cos_value += cos_val
                            total += 1
                return round(cos_value / total, 3)
            case None:
                return similarities
        return similarities()

    def bert_scorer(
        self, data: Dict[str, Any], aggregate: str = "mean"
    ) -> Union[Dict[str, Dict[str, float]], Dict[str, float]]:
        """Get the bert_score between the extracted and ground truth procedures.

        Parameters
        ----------
        data : Dict[str, Any]
            Dictionary containing the procedures.
        aggregate : str
            How to aggregate the result. If "mean", the mean bert_score is returned, if None the entire dictionary of similarities is returned. Default is None.

        Returns
        -------
        Union[Dict[str, Dict[str, float]], Dict[str, float]]
            The entire dictionary of similarities of the mean bert_scores.
        """
        bert_scores = defaultdict(dict)
        inputs = []

        for journal in data:
            for paper in data[journal]:
                bert_scores[journal][paper] = []
                for extraction in data[journal][paper]:
                    extr = self.preprocess_text(extraction[self.predicted_key])
                    ground = self.preprocess_text(extraction["ground_truth"])
                    inputs.append((
                        journal,
                        paper,
                        ground,
                        extr,
                    ))

        batch_size = 16
        batch_inputs = [inputs[i : i + batch_size] for i in range(0, len(inputs), batch_size)]
        for batch in tqdm(batch_inputs, desc="Scoring batches...", leave=False):
            cands = [b[3] for b in batch]
            refs = [b[2] for b in batch]
            p, r, f1 = score(cands, refs, model_type=self.embedding_model, device=DEVICE)
            p = p.cpu().tolist()
            r = r.cpu().tolist()
            f1 = f1.cpu().tolist()

            for i in range(len(p)):
                bert_scores[batch[i][0]][batch[i][1]].append({"P": p[i], "R": r[i], "F1": f1[i]})

        match aggregate:
            case "mean":
                p = 0
                r = 0
                f1 = 0
                total = 0
                for journal in bert_scores:
                    for paper in bert_scores[journal]:
                        for b_score in bert_scores[journal][paper]:
                            p += b_score["P"]
                            r += b_score["R"]
                            f1 += b_score["F1"]
                            total += 1
                return {
                    "P": round(p / total, 3),
                    "R": round(r / total, 3),
                    "F1": round(f1 / total, 3),
                }
            case None:
                return bert_scores

    @backoff.on_exception(backoff.constant, ValueError, interval=1, max_tries=2)
    async def call_llm(
        self, chain: RunnableSerializable, input: Dict[str, str]
    ) -> Coroutine[None, None, Tuple[str, PredictionScore]]:
        """Call LLMs api."""
        try:
            return await asyncio.wait_for(chain.ainvoke(input), timeout=self.timeout)
        except Exception as e:
            raise ValueError(f"An error occurred: {str(e)}, retrying...")

    async def run_multiple_chains(
        self, papers: List[Tuple[str, str, str]]
    ) -> List[Tuple[str, PredictionScore]]:
        """Run multiple LLM calls asynchrounously."""

        async def run_chain(
            paper: Tuple[str, str, str],
        ) -> Coroutine[None, None, Tuple[str, str, PredictionScore]]:
            """Run asynchronously the LLM client."""

            # get the section of the paper that contain the methodology and pass just them to the model
            async with self.semaphore:
                extracted, ground, synthesis_info = paper[2], paper[3], paper[4]

                try:
                    a: PredictionScore = await self.call_llm(
                        self.chain,
                        {
                            self.predicted_key: extracted,
                            "ground_truth": ground,
                            "synthesis_info": synthesis_info,
                        },
                    )
                    if paper[1] not in self.llm_judging[paper[0]]:
                        self.llm_judging[paper[0]][paper[1]] = []
                    async with self.__file_lock:
                        a = a.model_dump()

                        self.llm_judging[paper[0]][paper[1]].append(a)

                        if not Path(self.llm_judging_path).exists():
                            Path(self.llm_judging_path).mkdir(parents=True)
                        with Path.open(f"{self.llm_judging_path}/judgings.json", "w") as f:
                            json.dump(self.llm_judging, f, indent=4)

                    return paper[0], paper[1], a
                except Exception as e:
                    self.logger.error(f"An error occurred: {str(e)}, {paper[0]}: {paper[1]}")

        tasks = [run_chain(paper) for paper in papers]
        results = []
        for task in tqdm(
            asyncio.as_completed(tasks),
            total=len(tasks),
            desc="Scoring with LLMs..",
            dynamic_ncols=True,
            leave=False,
        ):
            result = await task
            results.append(result)

        return results

    async def llm_as_judge(
        self, extracted_vs_ground: Dict[str, Dict[str, str]]
    ) -> Dict[str, Dict[str, str]]:
        """Get the procedures from the paper by querying an LLM. The result will be saved in `self.save_dir/v{self.extract_version}/extracted.json`"""
        self.logger.info(f"Using {self.llm_name} as judge...")
        papers = []
        for journal in extracted_vs_ground:
            for paper in extracted_vs_ground[journal]:
                for ex in extracted_vs_ground[journal][paper]:
                    papers.append((
                        journal,
                        paper,
                        ex[self.predicted_key],
                        ex["ground_truth"],
                        ex["input"],
                    ))

        self.logger.info(f"Processing {len(papers)} extracted info.")

        chunks = [
            papers[i : i + self.max_concurrency]
            for i in range(0, len(papers), self.max_concurrency)
        ]

        for chunk in tqdm(chunks, total=len(chunks), desc=f"Chunks of len: {self.max_concurrency}"):
            await self.run_multiple_chains(chunk)

        params = {
            "model": self.llm_name,
            "prompt": self.prompt,
            "temperature": self.temperature,
            "seed": self.seed,
        }

        with Path.open(f"{self.llm_judging_path}/judge_params.json", "w") as f:
            json.dump(params, f, indent=4)

        # return the average similarity

        llm_score = 0
        total = 0

        for journal in self.llm_judging:
            for paper in self.llm_judging[journal]:
                for judges in self.llm_judging[journal][paper]:
                    llm_score += judges["procedure_similarity"]
                    total += 1

        return llm_score / total

    def evaluate(
        self,
        return_dataframe: bool,  # NOQA
        extracted_vs_ground: Dict[str, Any],
    ) -> Dict[str, Any]:
        """Return the result of the evalaution in form of EvaluationResult dict."""
        # embeddings = self.get_embeddings(
        #     data=extracted_vs_ground,
        #     return_dataframe=return_dataframe,
        # )

        num_samples = 0
        for journal in extracted_vs_ground:
            for paper in extracted_vs_ground[journal]:
                num_samples += len(extracted_vs_ground[journal][paper])

        # exact_match = self.exact_match(data=extracted_vs_ground)
        levenshtein = self.levenshtein(data=extracted_vs_ground, aggregate="mean")
        blue_score = self.blue_score(data=extracted_vs_ground, aggregate="mean")
        # cosine_similarity = self.cosine_similarity(embeddings=embeddings, aggregate="mean")
        # b_score = self.bert_scorer(data=extracted_vs_ground, aggregate="mean")
        labeling_scores = self.labeling_score(data=extracted_vs_ground)
        # labeling_lev = self.labeling_score(data=extracted_vs_ground)

        # labeling_scores = {"accuracy": labeling_acc, "levenshtein_similarity": labeling_lev}
        mean_len = self.len_difference(data=extracted_vs_ground)

        loop = asyncio.get_event_loop()
        llm_judge_score = (
            loop.run_until_complete(self.llm_as_judge(extracted_vs_ground))
            if self.llm_name is not None
            else None
        )

        print("\n")
        # self.logger.info(f"Exact match: {exact_match * 100:.2f}%.")
        self.logger.info(f"Mean (normalised) levenshtein dist: {levenshtein:.2f}")
        self.logger.info(f"Mean (normalised) levenshtein sim: {1 - levenshtein:.2f}")
        self.logger.info(f"Mean blue score: {blue_score:.2f}")
        self.logger.info(f"Labeling scores: {labeling_scores}")
        if llm_judge_score:
            self.logger.info(f"LLM judge score: {llm_judge_score:.2f}")

        # self.logger.info(f"Mean cosine similarity: {cosine_similarity:.2f}")
        # self.logger.info(f"Mean bert scores: {b_score}")
        self.logger.info(f"Mean len difference: {mean_len}")
        self.logger.info(f"Num samples: {num_samples}")

        print("\n")

        return EvaluationResult(
            # exact_match=exact_match,
            # mean_cosine_similariy=cosine_similarity,
            mean_levenshtein_dist=levenshtein,
            mean_levenshtein_sim=1 - levenshtein,
            mean_blue_score=blue_score,
            labeling_scores=labeling_scores,
            # bert_scores={},
            num_samples=num_samples,
            mean_len_diff=mean_len,
            llm_judge_score=llm_judge_score,
        ).to_json()
