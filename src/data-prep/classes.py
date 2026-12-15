"""Single source of truth for the detector classes and the public-dataset label mappings.

Change the names/order here and re-run the converters: nothing else hard-codes them.
"""

# Order = YOLO class id. Lights: only red and green exist on the real light (no orange class).
CLASSES = [
    "stop",
    "no_entry",
    "no_turn_right",
    "no_turn_left",
    "red_light",
    "green_light",
]

# Mapillary Traffic Sign Dataset (MTSD). Labels look like "regulatory--stop--g1";
# the gN suffix is a design variant, so match any N. First matching rule wins.
# "regulatory--wrong-way--*" is the US rectangular WRONG WAY sign, not a no-entry sign: not mapped.
MTSD_RULES = [
    (r"^regulatory--stop--g\d+$", "stop"),
    (r"^regulatory--no-entry--g\d+$", "no_entry"),
    (r"^regulatory--no-right-turn--g\d+$", "no_turn_right"),
    (r"^regulatory--no-left-turn--g\d+$", "no_turn_left"),
]

# Bosch Small Traffic Lights Dataset (BSTLD). No longer used (lights come from Gazebo + own photos);
# kept for reference. Yellow is not mapped, so frames with a yellow light are dropped by the converter.
BSTLD_MAP = {
    "Red": "red_light",
    "Green": "green_light",
}
# Lights that are present but must not become a box. Any other label (arrow lights such as
# "GreenLeft", "RedStraight"...) makes the converter drop the whole frame, so that an
# unlabeled light is never presented to the model as background.
BSTLD_IGNORE = {"off"}


# Gazebo auto-labelled datasets (trafficBot dataset.launch.py). Mapped BY NAME from each folder's data.yaml:
# their id order differs from ours (2 = interdit_gauche, 3 = interdit_droite there).
SIM_MAP = {
    "stop": "stop",
    "sens_interdit": "no_entry",
    "interdit_gauche": "no_turn_left",
    "interdit_droite": "no_turn_right",
    "feu_rouge": "red_light",
    "feu_vert": "green_light",
}


def class_id(name: str) -> int:
    return CLASSES.index(name)
