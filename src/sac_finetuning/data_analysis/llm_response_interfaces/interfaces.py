from typing import List

from pydantic import BaseModel, Field, ValidationInfo, field_validator


class SACsInfo(BaseModel):
    """Information on Single Atom Catalyst (SAC) synthesis."""

    atom: str = Field(
        description="The atomic species used as the catalyst (chemical symbol).",
    )
    support_material: str = Field(
        description="Support material (sometimes called surface) used in the synthesis of the Single Atom Catalyst.",
    )
    synthesis_procedure: str = Field(
        description="Report the verbatim Single Atom Catalyst synthesis procedure. Prepend to the synthesis procedure the correspondend precursors needed and their synthesis, only if needed to synthesize the Single Atom Catalyst.",
    )
    synthesis_method: str = Field(
        description="The type of synthesis method described in the procedure. The value must be on of the following:\n- 'Hybrid electrochemical high-temperature': Catalyst synthesized using cyclic voltammetry (CV), in a cell using two-electrode system, electrospinning method, electrochemical station + post treatment steps like carbonization/annealing/calcination/pyrolysis etc usually above usually above 300 or 400 C.\n- 'Electrochemical': Catalyst synthesized using cyclic voltammetry (CV), in a cell using two-electrode system, electrospinning method, galvanic displacement, electrochemical station.\n- 'Solution phase': Precursor A and B mixed/dissolved in solvent M followed by a set of unit operations including drying and the synthesis ends.. (Note: here there is no high temperature treatment like calcination/pyrolysis/ reduction/carbonization/annealing etc).\n- 'Vapour/Gas-phase': Chemical vapor deposition ( CVD), Atomic Layer deposition (ALD), Pulse laser deposition (PLD), molecular beam epitaxy, Plasma treatment.\n- 'High temperature': Powders (usually dry form) of the precursors are mixed and directly subjected to heat treatment like calcination/pyrolysis/ reduction or plain oven drying at lower temperatures (around 100 C).\n- 'Hybrid high temperature solution phase': Precursor A and B mixed/dissolved in solvent M followed by a set of unit operations including drying. Finally the dried sample is subjected to calcination/pyrolysis/ reduction/carbonization/annealing at high temperature (usually above 300 or 400 C ) for X hours at ramp rate of Z C/min.\n- Mechanochemical: Ball milling + post treatment steps like carbonization/annealing/calcination/pyrolysis etc usually above usually above 300 or 400 C.\n- Photochemical: Photochemical deposition / Photoreduction steps/ Irradiation / UV treatment.",
        default="",
    )
    catalysis_type: str = Field(
        description="Define the type of catalysis. The type of catalysis must be one of the following: 'Electro', 'Organic', 'Photo' or 'Thermo'.",
        default="",
    )

    def __hash__(self):
        """"""
        return hash(
            frozenset([
                value
                if not isinstance(value, list)
                else "\n".join([element.model_dump_json() for element in value])
                for value in self.__dict__.values()
            ])
        )

    def __eq__(self, other):
        """"""
        if not isinstance(other, type(self)):
            return NotImplemented
        for key in self.__dict__:
            if self.__dict__[key] != other.__dict__[key]:
                return False
        return True


class PaperInfo(BaseModel):
    """Paper info and Single Atom Catalysts (SACs) synthesis information."""

    is_SAC: bool = Field(description="If the paper is about SACs (True) or not (False).")
    experimental: bool = Field(
        description="If the paper is experimental (contains the procedure used to synthesize the SAC, True) or computational (False)."
    )
    sac_info: List[SACsInfo] = Field(
        description="Information about the Single Atom Catalysts (SACs) synthesis for each of the SAC presented in the paper. There could be multiple procedures in the paper. When there is a placeholder for the atom, expand that placeholder and have one synthesis protocol for each of the metal identified with that placeholder. If for multiple SAC the procedure is similar to previous one, just modify the procedure to adapt to the procedure of the right SAC.",
        default_factory=list,
    )

    @field_validator("sac_info", mode="after")
    def drop_duplicates_sac(cls, v: List[SACsInfo], info: ValidationInfo) -> List[SACsInfo]:  # NOQA
        """"""
        _ = info
        return list(set(v))


class PredictionScore(BaseModel):
    """Higlight the differences between the predicted and the ground truth synthesis procedure. Score the predictions based on its similarity to the ground truth."""

    report: str = Field(
        description="A report of the procedural differences between the prediction and the ground truth. Label the differences in one of the following labels: **substantial**, **minor**, **irrelevant**."
    )

    procedure_similarity: float = Field(
        description="A score in the range [0, 1] summarising how well the prediction align with the ground truth.\n0.0: The predicted procedure is completely different than the ground truth.\n0.1-0.2: There is a significant discrepancy between the predicted outcome and the ground truth.\n0.3-0.4: There is a moderate to large discrepancy between the predicted outcome and the ground truth.\n0.5: There is a moderate mismatch between the predicted outcome and the ground truth, suggesting there is some discrepancy but it's not extreme.\n0.6-0.7: There is a small to moderate match between the predicted outcome and the ground truth.\n0.8-0.9: There is a large to very large match between the predicted outcome and the ground truth.\n1.0: The predicted procedure is equal to the ground truth.",
        ge=0,
        le=1,
    )
