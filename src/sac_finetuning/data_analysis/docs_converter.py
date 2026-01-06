import json
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path, PosixPath
from typing import Dict, List, Self

from docling.datamodel.base_models import InputFormat
from docling.datamodel.pipeline_options import PdfPipelineOptions
from docling.document_converter import DocumentConverter, PdfFormatOption
from tqdm import tqdm

from sac_finetuning.data_analysis.utils import FILTER_REGISTRY, init_logger


@dataclass
class DocsConverter:
    """
    Documents converter that extracts and divides documents into sections.

    Attributes
    ----------

    files : List[PosixPath]
        A list of document PosixPath to be parsed
    save_on_processing : bool
        If the converted documents have to be saved during the conversion to save intermediate results, default is True.

    Methods
    -------

    parse_docs()
        Parse the docs into a markdown format file with the paper sections.
    get_docs()
        Return the parsed documents indexed by journal and title.
    to_json()
        Save the docs dictionary into json format.
    to_markdown()
        Save each doc as markdown.

    """

    files: List[PosixPath]
    save_dir: str
    save_on_processing: bool = True
    verbose: bool = True

    def __post_init__(self):
        """
        Initialise private attribute: `__logger`, `__docs`, `__loaded`.
        """
        self.__logger = init_logger(__name__, self.verbose)
        self.__docs: Dict[str, Dict[str, str]] = defaultdict(dict)
        self.__loaded: List[Path] = []
        self.load_from_markdown(self.save_dir + "/raw")

    def convert_docs(self) -> Self:
        """Convert the pdf into markdown.

        Returns
        -------
        Self
            self
        """

        pipeline_options = PdfPipelineOptions()
        pipeline_options.do_ocr = False
        pipeline_options.do_table_structure = True

        converter = DocumentConverter(
            format_options={
                InputFormat.PDF: PdfFormatOption(
                    pipeline_options=pipeline_options,
                ),
            }
        )

        if len(self.files) == len(self.__loaded):
            self.__logger.info("All data already loaded")
            return self

        files: List[Path] = [
            file for file in self.files if file.name.replace(file.suffix, "") not in self.__loaded
        ]

        if len(self.__loaded) != 0:
            self.__logger.info(
                f"There were {len(self.__loaded)}/{len(self.files)} already loaded. Loading the remaining {len(files)} files."
            )

        self.__logger.info(f"Num files: {len(files)}")
        docs = converter.convert_all(files, max_num_pages=100, raises_on_error=False)

        for i, file in tqdm(enumerate(files), total=len(files)):
            try:
                doc = next(docs)
            except Exception as e:
                self.__logger.error(f"Error: {e}. File: {file}")
                continue

            # file = files[i]
            file_name = file.name.replace(file.suffix, "")
            journal_name = file.parent.name

            if doc.status == "success":
                d = doc.document.export_to_markdown()
                self.__docs[journal_name][file_name] = d
            else:
                self.__logger.debug(f"Information couldn't be extracted from '{file}.'")

            if i % 10 == 0 and self.save_on_processing:
                self.__logger.debug(
                    f"Total number of papers converted and saved: {i + len(self.__loaded)}/{len(self.files)}."
                )
                self.to_markdown(save_dir=self.save_dir + "/raw")
                # self.to_json(save_dir=save_dir)

        if self.save_on_processing:
            self.to_markdown(save_dir=self.save_dir + "/raw")
            # self.to_json(save_dir=save_dir)

        return self

    def clean_docs(self, save_format="md") -> Self:
        """Clean markdown file by applying filters.

        Returns
        -------
        Self
            self
        """
        clean_dir = self.save_dir + "/clean"
        raw_dir = self.save_dir + "/raw"
        clean_journals = set([journal.name for journal in Path(f"{clean_dir}/markdown").iterdir()])
        raw_journals = set([journal.name for journal in Path(f"{raw_dir}/markdown").iterdir()])

        self.__logger.info(f"Missing {raw_journals - clean_journals} journals.")

        if (
            not Path(clean_dir).exists()
            or not any(Path(clean_dir).iterdir())
            or len(raw_journals - clean_journals) != 0
        ):
            self.__logger.debug("Start cleaning the documents.")
            num_docs = sum([
                len(self.__docs[journal_name].values()) for journal_name in self.__docs.keys()
            ])
            with tqdm(total=num_docs, desc="Cleaning the documents...") as pbar:
                keys_to_remove = []
                for journal_name, journal_dict in self.__docs.items():
                    if journal_name in raw_journals.intersection(clean_journals):
                        continue
                    for file_name, md in journal_dict.items():
                        try:
                            clean_doc = FILTER_REGISTRY[journal_name](md)
                        except:  # NOQA
                            clean_doc = FILTER_REGISTRY["base"](md)

                        if clean_doc != "":
                            self.__docs[journal_name][file_name] = clean_doc
                        else:
                            keys_to_remove.append((journal_name, file_name))

                        pbar.update(1)

            for key in keys_to_remove:
                del self.__docs[key[0]][key[1]]
            self.__logger.debug("Documents cleaned.")

            if save_format == "md":
                self.to_markdown(clean_dir)
            elif save_format == "json":
                self.to_json(clean_dir)
            else:
                self.__logger.error(f"Save format {save_format} not supported.")
        else:
            self.__logger.info(f"Found clean documents. Loading from {clean_dir}")
            self.load_from_markdown(clean_dir)
        return self

    def get_docs(self) -> Dict[str, Dict[str, str]]:
        """Getter for `self.__docs` parameter.

        Returns
        -------
        Dict[str, Dict[str, str]]
            Docs dictionary.
        """
        return self.__docs

    def set_docs(self, docs: Dict[str, Dict[str, str]]) -> None:
        """Setter for `self.__docs` parameter.

        Parameters
        ----------
        docs : Dict[str, Dict[str, str]]
            Docs dictionary.

        Returns
        -------
        None
        """
        self.__docs = docs

    def load_from_markdown(self, file_path: str) -> Self:
        """Load docs from markdown files.

        Parameters
        ----------
        file_path : str
            The base folder for the markdown files.

        Returns
        -------
        Self
            self
        """
        if Path(f"{file_path}/markdown").exists():
            self.__loaded = []

            provided_file_prefixes = set(Path(f).name.replace(f.suffix, "") for f in self.files)

            self.__docs = defaultdict(dict)
            for journal in Path(f"{file_path}/markdown").iterdir():
                journal_name = journal.name

                if journal.is_dir():
                    for file in Path(journal).iterdir():
                        file_name = file.name.replace(file.suffix, "")
                        if file_name in provided_file_prefixes:
                            self.__loaded.append(file_name)
                            with Path.open(file, "r") as fp:
                                md = fp.read()
                            self.__docs[journal_name][file_name] = md

            self.__logger.info(f"Successfully loaded {len(self.__loaded)} files.")
        else:
            self.__logger.debug("No file to be loaded.")
        return self

    def load_from_json(self, file_path: str) -> Self:
        """Load docs from json file.

        Parameters
        ----------
        file_path : str
            The location of the file from which we loas the json.

        Returns
        -------
        Self
            self
        """
        if len(self.__docs) != 0:
            self.__logger.debug("Docs were already initialised.")
            return self
        if Path(f"{file_path}/docs.json").exists:
            with Path.open(f"{file_path}/docs.json") as f:
                self.__docs = json.load(f)
        else:
            self.__logger.error(
                f"Docs could not be loaded. File `{file_path}/docs.json` does not exist."
            )
        return self

    def to_json(self, save_dir: str = ".") -> None:
        """Save the converted documents into a json file.

        Parameters
        ----------
        save_dir : str, optional
            The save directory in which the file will be stored, by default "."
        """
        save_path = Path(f"{save_dir}/docs.json")

        if not save_path.parent.exists():
            save_path.parent.mkdir(parents=True)

        if len(self.__docs) != 0:
            with Path.open(save_path, "w") as f:
                json.dump(self.__docs, f, indent=4)

    def to_markdown(self, save_dir: str = ".") -> None:
        """Save the converted documents into markdown files.

        Parameters
        ----------
        save_dir : str, optional
            The save directory in which the files will be stored, by default "."
        """
        save_path = Path(f"{save_dir}/markdown")

        for journal_name in self.__docs.keys():
            journal_path = Path(save_path / journal_name)

            if not journal_path.exists():
                journal_path.mkdir(parents=True)

        for journal_name, journal_dict in self.__docs.items():
            for file_name, md in journal_dict.items():
                save_file_path = Path(save_path / f"{journal_name}/{file_name}.md")
                with Path.open(save_file_path, "w") as f:
                    f.write(md)
