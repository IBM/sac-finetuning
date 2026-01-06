import asyncio
import os
from pathlib import Path
from typing import Dict, List

from sac_finetuning.data_analysis.docs_converter import DocsConverter
from sac_finetuning.data_analysis.procedure_extractor import ProcedureExtractor


def get_parsed_docs(
    files: List[Path],
    save_dir: str = "./sac/data/parsed",
    save_on_processing: bool = True,
    verbose: bool = False,
) -> Dict[str, Dict[str, str]]:
    """Get the parsed document into a dictionary.

    Parameters
    -------
    files: List[Path]
        The location of the pdf to convert.
    save_dir: str
        The directory in which save the converted files.
    save_on_processing: bool
        Whether to save the converted files on processing or only at the end of the process.

    Returns
    -------
    Dict[str, Dict[str, str]]
        A dictionary with the journal as key and a dictionary of papers and md string as value.
    """

    docs_converter = DocsConverter(files, save_dir, save_on_processing, verbose)

    ## parse the remaining
    docs_converter = docs_converter.convert_docs()

    if not save_on_processing:
        docs_converter.to_markdown(f"{save_dir}/raw")

    docs_converter = docs_converter.clean_docs()

    return docs_converter.get_docs()


## EXTRACT


def extract_info(
    docs: Dict[str, Dict[str, str]], extract_version: str, **kwargs
) -> Dict[str, Dict[str, str]]:
    """Extracting informations from the papers."""

    # api_key = os.environ["WATSONX_API_KEY"]
    api_key = os.environ["RITS_API_KEY"]
    project_id = os.environ["PROJECT_ID"]

    extractor = ProcedureExtractor(
        api_key=api_key, project_id=project_id, docs=docs, extract_version=extract_version, **kwargs
    )
    extracted = asyncio.run(extractor.get_procedures())

    return extracted
