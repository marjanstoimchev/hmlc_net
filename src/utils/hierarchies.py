"""
Hierarchy depth definitions for each dataset.

These mappings define the depth of each class in the hierarchy:
- depth 0: root level classes
- depth 1: first level children
- depth 2: second level children
- etc.

NOTE: These are placeholder hierarchies. You should update them based on your
actual class hierarchies from the HuggingFace datasets.
"""

from typing import Dict, List


# BigEarthNet-43 HMLC hierarchy
# Based on CORINE Land Cover nomenclature
BIGEARTHNET_43_DEPTHS: Dict[str, int] = {
    # Level 1 (main classes)
    "Urban fabric": 0,
    "Industrial or commercial units": 0,
    "Arable land": 0,
    "Permanent crops": 0,
    "Pastures": 0,
    "Complex cultivation patterns": 0,
    "Land principally occupied by agriculture, with significant areas of natural vegetation": 0,
    "Agro-forestry areas": 0,
    "Broad-leaved forest": 0,
    "Coniferous forest": 0,
    "Mixed forest": 0,
    "Natural grassland and sparsely vegetated areas": 0,
    "Moors, heathland and sclerophyllous vegetation": 0,
    "Transitional woodland, shrub": 0,
    "Beaches, dunes, sands": 0,
    "Inland wetlands": 0,
    "Coastal wetlands": 0,
    "Inland waters": 0,
    "Marine waters": 0,
    # Add more based on your actual 43 classes
}


# BigEarthNet-19 HMLC hierarchy
BIGEARTHNET_19_DEPTHS: Dict[str, int] = {
    # Simplified hierarchy with 19 classes
    "Urban fabric": 0,
    "Industrial or commercial units": 0,
    "Arable land": 0,
    "Permanent crops": 0,
    "Pastures": 0,
    "Complex cultivation patterns": 0,
    "Land principally occupied by agriculture": 0,
    "Agro-forestry areas": 0,
    "Broad-leaved forest": 0,
    "Coniferous forest": 0,
    "Mixed forest": 0,
    "Natural grassland": 0,
    "Moors and heathland": 0,
    "Sclerophyllous vegetation": 0,
    "Transitional woodland/shrub": 0,
    "Beaches, dunes, sands": 0,
    "Inland wetlands": 0,
    "Inland waters": 0,
    "Marine waters": 0,
}


# UCM (UC Merced) HMLC hierarchy
UCM_DEPTHS: Dict[str, int] = {
    # 21 scene categories - you can define hierarchy if needed
    "agricultural": 0,
    "airplane": 0,
    "baseballdiamond": 0,
    "beach": 0,
    "buildings": 0,
    "chaparral": 0,
    "denseresidential": 0,
    "forest": 0,
    "freeway": 0,
    "golfcourse": 0,
    "harbor": 0,
    "intersection": 0,
    "mediumresidential": 0,
    "mobilehomepark": 0,
    "overpass": 0,
    "parkinglot": 0,
    "river": 0,
    "runway": 0,
    "sparseresidential": 0,
    "storagetanks": 0,
    "tenniscourt": 0,
}


# AID (Aerial Image Dataset) MLC hierarchy
AID_DEPTHS: Dict[str, int] = {
    # 30 scene categories - you can define hierarchy if needed
    "Airport": 0,
    "BareLand": 0,
    "BaseballField": 0,
    "Beach": 0,
    "Bridge": 0,
    "Center": 0,
    "Church": 0,
    "Commercial": 0,
    "DenseResidential": 0,
    "Desert": 0,
    "Farmland": 0,
    "Forest": 0,
    "Industrial": 0,
    "Meadow": 0,
    "MediumResidential": 0,
    "Mountain": 0,
    "Park": 0,
    "Parking": 0,
    "Playground": 0,
    "Pond": 0,
    "Port": 0,
    "RailwayStation": 0,
    "Resort": 0,
    "River": 0,
    "School": 0,
    "SparseResidential": 0,
    "Square": 0,
    "Stadium": 0,
    "StorageTanks": 0,
    "Viaduct": 0,
}


def get_depths_dict(dataset_name: str) -> Dict[str, int]:
    """
    Get the depth mapping for a given dataset.

    Args:
        dataset_name: One of 'bigearthnet43', 'bigearthnet19', 'ucm', 'aid'

    Returns:
        Dictionary mapping class names to their hierarchy depths
    """
    dataset_name = dataset_name.lower()

    if dataset_name == "bigearthnet43":
        return BIGEARTHNET_43_DEPTHS
    elif dataset_name == "bigearthnet19":
        return BIGEARTHNET_19_DEPTHS
    elif dataset_name == "ucm":
        return UCM_DEPTHS
    elif dataset_name == "aid":
        return AID_DEPTHS
    else:
        raise ValueError(
            f"Unknown dataset: {dataset_name}. "
            f"Must be one of: bigearthnet43, bigearthnet19, ucm, aid"
        )


def get_depths_list(label_names: List[str], depths_dict: Dict[str, int]) -> List[int]:
    """
    Convert a depth dictionary to a list matching the order of label_names.

    Args:
        label_names: Ordered list of class names
        depths_dict: Dictionary mapping class names to depths

    Returns:
        List of depths in the same order as label_names
    """
    return [depths_dict.get(name, 0) for name in label_names]
