"""The four kinds of road damage, in the order of the class numbers 0 to 3."""

from dataclasses import dataclass


@dataclass(frozen=True)
class Damage:
    code: str  # the code in the RDD2022 annotations
    key: str
    en: str
    hi: str
    points: int  # how much one of these adds to the repair priority in the demo


DAMAGE = (
    Damage("D00", "longitudinal_crack", "Longitudinal crack", "लंबाई में दरार", 1),
    Damage("D10", "transverse_crack", "Transverse crack", "आड़ी दरार", 1),
    Damage("D20", "alligator_crack", "Alligator crack", "जालीदार दरारें", 2),
    Damage("D40", "pothole", "Pothole", "गड्ढा", 3),
)
CODES = [damage.code for damage in DAMAGE]
NAMES = [damage.en for damage in DAMAGE]
POTHOLE = CODES.index("D40")

COUNTRIES = {  # name in the file names: name for people
    "India": "India",
    "Japan": "Japan",
    "Czech": "Czechia",
    "Norway": "Norway",
    "United_States": "United States",
    "China_MotorBike": "China (motorbike)",
    "China_Drone": "China (drone)",
}
