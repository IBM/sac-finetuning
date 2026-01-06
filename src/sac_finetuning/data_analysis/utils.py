import json
import logging
import random
import re
from pathlib import Path
from typing import Any, Dict, List

import coloredlogs
import pandas as pd
from json_repair import repair_json
from langchain_core.messages.ai import AIMessage
from langchain_core.runnables import RunnableLambda
from langchain_text_splitters import CharacterTextSplitter, RecursiveCharacterTextSplitter
from readchar import key, readkey
from transformers import AutoTokenizer


## LOGGER
def init_logger(name: str, verbose: bool = False) -> logging.Logger:
    """
    Initialize `~logger.Logger` instance.
    """
    level = "DEBUG" if verbose else "INFO"
    __logger = logging.getLogger(name)
    coloredlogs.install(level=level, logger=__logger)

    return __logger


## FILTERS


def base_filter(markdown: str) -> str:
    """
    Filter to cleanup papers.
    """

    markdown = re.sub(r"^(.*\n)*?##.*", "", markdown, count=1)

    markdown = re.sub(r"\n?<!-- image -->\n", "", markdown)
    markdown = re.sub(r"\n\nFigure.*\n\n", " ", markdown)
    markdown = re.sub(r"\n\nFig.*\n\n", " ", markdown)
    markdown = re.sub(
        r"^\s*(https?://[^\s]+|ftp://[^\s]+|www\.[^\s]+)\s*$\n?", "", markdown, flags=re.MULTILINE
    )
    markdown = re.sub(
        r"## References.*?(?=^##|\Z)", "", markdown, flags=re.DOTALL | re.MULTILINE
    )  # remove References sections

    patterns = [
        re.compile(
            r"^(.*" + re.escape("Received:") + r".*\n)((?:.*\n){0," + str(3) + r"})", re.MULTILINE
        ),
        re.compile(
            r"^(.*" + re.escape("Revised:") + r".*\n)((?:.*\n){0," + str(3) + r"})", re.MULTILINE
        ),
        re.compile(
            r"^(.*" + re.escape("Accepted:") + r".*\n)((?:.*\n){0," + str(3) + r"})", re.MULTILINE
        ),
        re.compile(
            r"^(.*" + re.escape("Published:") + r".*\n)((?:.*\n){0," + str(3) + r"})", re.MULTILINE
        ),
        re.compile(
            r"^(.*" + re.escape("Published online:") + r".*\n)((?:.*\n){0," + str(3) + r"})",
            re.MULTILINE,
        ),
    ]

    for pattern in patterns:
        markdown = re.sub(pattern, "", markdown)
    return markdown


def filter_jmca(markdown: str) -> str:
    """
    Filter to cleanup jmca papers.
    """
    markdown = base_filter(markdown=markdown)

    pattern = re.compile(
        r"^(.*?)(" + re.escape("rsc.li/materials-a\n\n") + r")", re.DOTALL | re.MULTILINE
    )
    markdown = re.sub(pattern, "", markdown)
    markdown = re.sub(r"View Article Online.*\n", "", markdown)
    markdown = re.sub(r"https://doi.org/.*", "", markdown)
    markdown = re.sub(r"## Con /uniFB02 icts of interest*\n?.*", "", markdown, flags=re.DOTALL)
    markdown = re.sub(r"## Author contributions*\n?.*", "", markdown, flags=re.DOTALL)

    return markdown


def filter_acs_catal(markdown: str) -> str:
    """
    Filter to cleanup acs_catal and jacs papers.
    """
    markdown = base_filter(markdown=markdown)

    pattern = re.compile(r"^(.*?)(?=" + re.escape("ABSTRACT") + r")", re.DOTALL | re.MULTILINE)
    markdown = re.sub(pattern, "", markdown)
    markdown = markdown.replace("* s ı\n\n", "")
    markdown = re.sub(r"## ■ ASSOCIATED CONTENT.*\n?.*", "", markdown, flags=re.DOTALL)
    markdown = re.sub(r"## ASSOCIATED CONTENT.*\n?.*", "", markdown, flags=re.DOTALL)

    markdown = re.sub(r"\n\n.*Supporting Information.*\n\n", " ", markdown)

    return markdown


def filter_nat_commun(markdown: str) -> str:
    """
    Filter to cleanup nat_commun and jacs papers.
    """
    markdown = base_filter(markdown=markdown)

    if "MinionPro" in markdown:  ## nanoresearch
        markdown = ""

    markdown = re.sub(r"## References.*\n?.*", "", markdown, flags=re.DOTALL)
    markdown = re.sub(r"## Notes and references.*\n?.*", "", markdown, flags=re.DOTALL)

    return markdown


FILTER_REGISTRY = {
    "base": base_filter,
    "acs_catal": filter_acs_catal,
    "jacs": filter_acs_catal,
    "jmca": filter_jmca,
    "nano_research": filter_nat_commun,  # try to remove the papers that are nonsense
    "nat_commun": filter_nat_commun,
    "chem_comm": filter_acs_catal,
    "app_materials_interface": filter_acs_catal,
    "wiley": filter_acs_catal,
}


## DATASET


def save_jsonl(data: List[Dict[str, str]], name: str, save_dir: str) -> None:
    """Save to jsonl files."""
    with Path.open(f"{save_dir}/{name}.jsonl", "w") as f:
        for d in data:
            j = json.dumps(d) + "\n"
            f.write(j)


def extracted_to_dataset(
    extracted: Dict[str, Any], dataset_dir: str, extract_version: str
) -> List[Dict[str, str]]:
    """Provide dataset for instuction tuning."""
    random.seed(42)
    json_list = []
    for journal in extracted:
        for paper in extracted[journal]:
            if (
                not extracted[journal][paper]["is_SAC"]
                or not extracted[journal][paper]["experimental"]
            ):
                continue
            paper_info = extracted[journal][paper]
            for info in paper_info["sac_info"]:
                if (
                    info["atom"] != ""
                    and info["support_material"] != ""
                    and info["synthesis_procedure"] != ""
                ):
                    json_list.append({"journal": journal, "paper": paper, **info, "info": info})

    df = pd.read_csv(
        Path(dataset_dir).parent / "ground_truth/wiley_elsevier/ground_truth.csv",
        encoding="ISO-8859-1",
    )
    # dois = set([d.lower().replace("/", "_") for d in df["DOI"].to_list()])

    titles = df["title"].values
    dois = []
    files = []
    if "DOI" in df:
        dois = [doi.lower().replace("/", "_") for doi in df["DOI"].values if isinstance(doi, str)]
    for journal in Path(f"{Path(dataset_dir).parent}/converted/clean/markdown").iterdir():
        if journal.is_dir():
            for paper in Path(journal).iterdir():
                paper_name = paper.name.replace(".md", "")
                if paper_name in titles or paper_name in dois:
                    files.append(paper_name)

    json_list_no_train = [j for j in json_list if j["paper"] not in files]
    test_data = [j for j in json_list if j["paper"] in files]

    df = pd.DataFrame(test_data)
    df_unique = df.drop_duplicates([
        c for c in df.columns if c not in ["info", "synthesis_procedure"]
    ])
    prediction_test_data = df_unique.to_dict(orient="records")

    random.shuffle(json_list_no_train)

    train_data, val_data = (
        json_list_no_train[: int(0.8 * len(json_list_no_train))],
        json_list_no_train[int(0.8 * len(json_list_no_train)) :],
    )

    if not Path(f"{dataset_dir}/v{extract_version}/splits").exists():
        Path(f"{dataset_dir}/v{extract_version}/splits").mkdir(parents=True)

    save_jsonl(train_data, name="train", save_dir=f"{dataset_dir}/v{extract_version}/splits")
    save_jsonl(test_data, name="test", save_dir=f"{dataset_dir}/v{extract_version}/splits")
    save_jsonl(
        prediction_test_data,
        name="prediction_test",
        save_dir=f"{dataset_dir}/v{extract_version}/splits",
    )  # no duplicates for the predictors: atom, support_material, etc...
    save_jsonl(val_data, name="validation", save_dir=f"{dataset_dir}/v{extract_version}/splits")


def wrapper_repair_json(input: AIMessage):
    """Repair jsons."""
    input.content = repair_json(input.content)
    return input


JsonRepair = RunnableLambda(wrapper_repair_json)


def split_paper_chunks(paper: str, chunk_size=120000, chunk_overlap=30000) -> List[str]:
    """Split papers in chunks."""

    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        length_function=len,
        is_separator_regex=False,
    )
    return text_splitter.split_text(paper)


def ask_for_answer(desc: str, options: List[Any]):
    """Interactive answer choice"""
    print(desc)
    index = 0
    while True:
        for i, option in enumerate(options):
            if i == index:
                print(f"[*] \033[34m{option}\033[0m")
            else:
                print(f"[ ] {option}")

        k = readkey()

        if k == key.DOWN:
            index = min(len(options) - 1, index + 1)
            print("\033[F\033[K" * (len(options)), end="")
        elif k == key.UP:
            index = max(0, index - 1)
            print("\033[F\033[K" * (len(options)), end="")

        elif k == key.ENTER:
            break

    return options[index]


def split_paper_tokens(
    text: str,
    model_name: str,
    chunk_size: int = 25000,
    chunk_overlap: int = 3000,
) -> List[str]:
    """Split papers in chunks."""

    tokenizer = AutoTokenizer.from_pretrained(model_name)

    text_splitter = CharacterTextSplitter.from_huggingface_tokenizer(
        tokenizer, chunk_size=chunk_size, chunk_overlap=chunk_overlap
    )

    return text_splitter.split_text(text)
