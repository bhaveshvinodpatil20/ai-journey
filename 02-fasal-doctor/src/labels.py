"""The 19 classes: four crops that are common on Indian farms, in the order the models use.

The Hindi names are ours. Have them checked by someone who farms or teaches in Hindi.
"""

from typing import NamedTuple


class Label(NamedTuple):
    key: str  # the name the models store
    crop: str
    disease: str
    crop_hi: str
    disease_hi: str
    lab: str  # folder in PlantVillage
    # Folder in PlantDoc. It has no photos of three classes, and only two of spider mites, which is
    # too few to measure anything.
    field: str | None = None

    @property
    def en(self) -> str:
        return f"{self.crop}: {self.disease}"

    @property
    def hi(self) -> str:
        return f"{self.crop_hi}: {self.disease_hi}"


# fmt: off
LABELS = [
    Label("corn_gray_leaf_spot", "Corn", "Gray leaf spot", "मक्का", "धूसर पत्ती धब्बा",
          "Corn_(maize)___Cercospora_leaf_spot Gray_leaf_spot", "Corn Gray leaf spot"),
    Label("corn_common_rust", "Corn", "Common rust", "मक्का", "सामान्य रतुआ",
          "Corn_(maize)___Common_rust_", "Corn rust leaf"),
    Label("corn_northern_leaf_blight", "Corn", "Northern leaf blight", "मक्का", "उत्तरी पत्ती झुलसा",
          "Corn_(maize)___Northern_Leaf_Blight", "Corn leaf blight"),
    Label("corn_healthy", "Corn", "Healthy", "मक्का", "स्वस्थ", "Corn_(maize)___healthy"),
    Label("pepper_bacterial_spot", "Bell pepper", "Bacterial spot", "शिमला मिर्च", "जीवाणु धब्बा",
          "Pepper,_bell___Bacterial_spot", "Bell_pepper leaf spot"),
    Label("pepper_healthy", "Bell pepper", "Healthy", "शिमला मिर्च", "स्वस्थ",
          "Pepper,_bell___healthy", "Bell_pepper leaf"),
    Label("potato_early_blight", "Potato", "Early blight", "आलू", "अगेती झुलसा",
          "Potato___Early_blight", "Potato leaf early blight"),
    Label("potato_late_blight", "Potato", "Late blight", "आलू", "पछेती झुलसा",
          "Potato___Late_blight", "Potato leaf late blight"),
    Label("potato_healthy", "Potato", "Healthy", "आलू", "स्वस्थ", "Potato___healthy"),
    Label("tomato_bacterial_spot", "Tomato", "Bacterial spot", "टमाटर", "जीवाणु धब्बा",
          "Tomato___Bacterial_spot", "Tomato leaf bacterial spot"),
    Label("tomato_early_blight", "Tomato", "Early blight", "टमाटर", "अगेती झुलसा",
          "Tomato___Early_blight", "Tomato Early blight leaf"),
    Label("tomato_late_blight", "Tomato", "Late blight", "टमाटर", "पछेती झुलसा",
          "Tomato___Late_blight", "Tomato leaf late blight"),
    Label("tomato_leaf_mold", "Tomato", "Leaf mold", "टमाटर", "पत्ती फफूंद",
          "Tomato___Leaf_Mold", "Tomato mold leaf"),
    Label("tomato_septoria_leaf_spot", "Tomato", "Septoria leaf spot", "टमाटर",
          "सेप्टोरिया पत्ती धब्बा", "Tomato___Septoria_leaf_spot", "Tomato Septoria leaf spot"),
    Label("tomato_spider_mites", "Tomato", "Two-spotted spider mites", "टमाटर",
          "दो धब्बों वाली मकड़ी (माइट)", "Tomato___Spider_mites Two-spotted_spider_mite"),
    Label("tomato_target_spot", "Tomato", "Target spot", "टमाटर", "टारगेट स्पॉट (गोल धब्बा)",
          "Tomato___Target_Spot"),
    Label("tomato_yellow_leaf_curl", "Tomato", "Yellow leaf curl virus", "टमाटर",
          "पीला पत्ती मरोड़ विषाणु", "Tomato___Tomato_Yellow_Leaf_Curl_Virus",
          "Tomato leaf yellow virus"),
    Label("tomato_mosaic_virus", "Tomato", "Mosaic virus", "टमाटर", "मोज़ेक विषाणु",
          "Tomato___Tomato_mosaic_virus", "Tomato leaf mosaic virus"),
    Label("tomato_healthy", "Tomato", "Healthy", "टमाटर", "स्वस्थ", "Tomato___healthy",
          "Tomato leaf"),
]
# fmt: on

KEYS = [label.key for label in LABELS]
CROPS = list(dict.fromkeys(label.crop for label in LABELS))
SHARED = [i for i, label in enumerate(LABELS) if label.field]  # classes that PlantDoc has too
