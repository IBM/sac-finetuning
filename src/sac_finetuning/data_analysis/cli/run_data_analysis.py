from pathlib import Path
from typing import List

import click
from omegaconf import OmegaConf

from sac_finetuning.data_analysis.run_utils import extract_info, get_parsed_docs
from sac_finetuning.data_analysis.utils import extracted_to_dataset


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
def main(configuration_path: Path, extract_version: str):
    """
    Convert papers to md and extract informations.
    """
    config = OmegaConf.load(configuration_path)
    converter_config = OmegaConf.to_container(config["converter"], resolve=True)
    extractor_config = OmegaConf.to_container(config["extractor"], resolve=True)

    data_folder = converter_config["data_folder"]
    save_dir = converter_config["save_dir"]
    save_on_processing = converter_config["save_on_processing"]

    verbose = converter_config["verbose"]

    files: List[Path] = []
    for journal in Path(data_folder).iterdir():
        if journal.is_dir():
            for paper in Path(journal).iterdir():
                files.append(paper)

    docs = get_parsed_docs(
        files=files, save_dir=save_dir, save_on_processing=save_on_processing, verbose=verbose
    )
    # docs = {key: docs[key] for key in docs if key in ["wiley"]}

    extracted = extract_info(docs=docs, extract_version=extract_version, **extractor_config)
    extracted_to_dataset(extracted, extractor_config["save_dir"], extract_version)


if __name__ == "__main__":
    main()
