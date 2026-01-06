import asyncio
import json
import logging
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Coroutine, Dict, List, Tuple

import backoff
from langchain_core.output_parsers import StrOutputParser
from langchain_core.output_parsers.pydantic import PydanticOutputParser
from langchain_core.prompts import PromptTemplate
from langchain_openai import ChatOpenAI
from tqdm import tqdm

from sac_finetuning.data_analysis.llm_response_interfaces.interfaces import PaperInfo
from sac_finetuning.data_analysis.utils import (
    JsonRepair,
    init_logger,
    split_paper_tokens,
)


@dataclass
class ProcedureExtractor:
    """
    Class that extracts the information from the paper.

    Attributes
    ----------

    api_key: str
        The API key for the LLM client.
    model: str
        The name of the model to use.
    base_url: str
        The url of the model to use.
    docs: Dict[str, Dict[str, str]]
        Docs dictionary.
    save_dir: str
        Path in which the information will be saved.
    prompt: str
        Base prompt to query the LLM.

    Methods
    -------

    get_metadata()
        Get the metadata from the paper by quering an LLM.

    """

    api_key: str
    project_id: str
    model: str
    base_url: str
    docs: Dict[str, Dict[str, str]]
    extract_version: str
    save_dir: str
    prompt: str
    max_concurrency: int = 256
    temperature: int = 0
    seed: int = 42
    chunk_size: int = 130000
    chunk_overlap: int = 20000
    timeout: int = 400
    verbose: bool = True

    def __post_init__(self) -> None:
        """Initialise logger and LLM client and Parser."""

        self.__logger = init_logger(__name__, self.verbose)
        self.__logger.debug("Initialised ProcedureExtractor.")
        self.llm = ChatOpenAI(
            api_key=self.api_key,
            model=self.model,
            base_url=self.base_url,
            temperature=self.temperature,
            seed=self.seed,
            default_headers={"RITS_API_KEY": self.api_key},  # needed for RITS authentication
        )

        self.__logger.info(f"Chunks size: {self.chunk_size}, Chunks overlap: {self.chunk_overlap}")

        logging.getLogger("httpx").setLevel(logging.WARNING)
        logging.getLogger("httpcore").setLevel(logging.WARNING)
        logging.getLogger("openai._base_client").setLevel(logging.WARNING)
        logging.getLogger("ibm_watsonx_ai.wml_resource").setLevel(logging.WARNING)

        parser = PydanticOutputParser(pydantic_object=PaperInfo)

        prompt_free = PromptTemplate(
            template=self.prompt["free"],
            input_variables=["paper"],
        )
        prompt_chunks = PromptTemplate(
            template=self.prompt["chunks"],
            input_variables=["extracted_chunks"],
        )
        prompt_structured = PromptTemplate(
            template=self.prompt["structured"],
            partial_variables={"format_instructions": parser.get_format_instructions()},
        )

        self.chain_free = prompt_free | self.llm | StrOutputParser()
        self.chain_chunks = prompt_chunks | self.llm | StrOutputParser()
        self.chain_extract = prompt_structured | self.llm | JsonRepair | parser
        self.chain_structured = {"extracted_data": self.chain_free} | self.chain_extract

        self.extracted = self.load_extracted()

        self.__file_lock = asyncio.Lock()
        self.semaphore = asyncio.Semaphore(self.max_concurrency)

        if not Path(self.save_dir).exists():
            Path(self.save_dir).mkdir(parents=True)

    @backoff.on_exception(backoff.constant, ValueError, interval=1, max_tries=2)
    async def call_llm(self, text: str) -> Coroutine[None, None, Tuple[str, PaperInfo]]:
        """Call LLMs api."""
        try:
            #     paper = split_paper_chunks(
            #         text, chunk_size=self.chunk_size, chunk_overlap=self.chunk_overlap
            #     )[0]
            #     return await asyncio.wait_for(
            #         self.chain_structured.ainvoke({"paper": paper}), timeout=self.timeout
            #     )
            # except BadRequestError as e:
            #     if "This model's maximum context length" in e.message:
            texts = split_paper_tokens(
                text=text,
                model_name=self.model,
                chunk_size=self.chunk_size,
                chunk_overlap=self.chunk_overlap,
            )[:4]

            if not texts:
                raise ValueError("Could not split the text")

            # with tqdm(total=1, desc="chain free", leave=False) as pbar:
            responses = await asyncio.wait_for(
                self.chain_free.abatch([{"paper": t} for t in texts]), timeout=self.timeout * 1.5
            )
            # pbar.update(1)

            r = ""
            if len(responses) > 1:
                for i, response in enumerate(responses):
                    r += f"Chunk {i}\n{response}\n"
                r = await asyncio.wait_for(
                    self.chain_chunks.ainvoke({"extracted_chunks": r}), timeout=self.timeout
                )
            elif len(responses) == 1:
                r = responses[0]

            # pbar.update(1)
            return await asyncio.wait_for(
                self.chain_extract.ainvoke({"extracted_data": r}), timeout=self.timeout
            )
        except Exception as e:
            raise ValueError(f"An error occurred: {str(e)}, retrying...")

    async def run_multiple_chains(
        self, papers: List[Tuple[str, str, str]]
    ) -> List[Tuple[str, PaperInfo]]:
        """Run multiple LLM calls asynchrounously."""

        async def run_chain(
            paper: Tuple[str, str, str],
        ) -> Coroutine[None, None, Tuple[str, str, PaperInfo]]:
            """Run asynchronously the LLM client."""

            # get the section of the paper that contain the methodology and pass just them to the model
            async with self.semaphore:
                try:
                    a: PaperInfo = await self.call_llm(paper[2])
                    async with self.__file_lock:
                        a = a.model_dump()

                        self.extracted[paper[0]][paper[1]] = a

                        if not Path(f"{self.save_dir}/v{self.extract_version}").exists():
                            Path(f"{self.save_dir}/v{self.extract_version}").mkdir(parents=True)
                        with Path.open(
                            f"{self.save_dir}/v{self.extract_version}/extracted.json", "w"
                        ) as f:
                            json.dump(self.extracted, f, indent=4)

                    return paper[0], paper[1], a
                except Exception as e:
                    self.__logger.error(f"An error occurred: {str(e)}, {paper[0]}: {paper[1]}")

        tasks = [run_chain(paper) for paper in papers]
        results = []
        for task in tqdm(
            asyncio.as_completed(tasks),
            total=len(tasks),
            desc="Extracting through llm..",
            dynamic_ncols=True,
            leave=False,
        ):
            result = await task
            results.append(result)

        return results

    async def get_procedures(
        self, papers_to_extract: List[str] = None
    ) -> Dict[str, Dict[str, str]]:
        """Get the procedures from the paper by querying an LLM. The result will be saved in `self.save_dir/v{self.extract_version}/extracted.json`"""

        papers = []

        for journal in self.docs.keys():
            for paper in self.docs[journal].keys():
                if (
                    journal not in self.extracted.keys()
                    or paper not in self.extracted[journal].keys()
                    and (papers_to_extract is None or paper in papers_to_extract)
                ):
                    papers.append((journal, paper, self.docs[journal][paper]))

        if len(papers) == 0:
            return self.extracted

        self.__logger.info(f"Processing {len(papers)} remaining papers")

        # chunks = [
        #     papers[i : i + self.max_concurrency]
        #     for i in range(0, len(papers), self.max_concurrency)
        # ]

        # for chunk in tqdm(chunks, total=len(chunks), desc=f"Chunks of len: {self.max_concurrency}"):
        await self.run_multiple_chains(papers)

        params = {
            "model": self.model,
            "prompt": self.prompt,
            "temperature": self.temperature,
            "seed": self.seed,
            "git_tag": f"v{self.extract_version}",
        }

        with Path.open(f"{self.save_dir}/v{self.extract_version}/params.json", "w") as f:
            json.dump(params, f, indent=4)

        return self.extracted

    def load_extracted(self) -> Dict[str, Dict[str, str]]:
        """Load pre existing extracted data."""
        if Path(f"{self.save_dir}/v{self.extract_version}/extracted.json").exists():
            self.__logger.debug("Extracted information found. Loading...")
            with Path.open(f"{self.save_dir}/v{self.extract_version}/extracted.json", "r") as f:
                x: Dict[str, Dict[str, str]] = json.load(f)
                return defaultdict(dict, x)
        else:
            return defaultdict(dict)
