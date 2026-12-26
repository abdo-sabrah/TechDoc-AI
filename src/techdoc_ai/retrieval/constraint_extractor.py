
import re
import unicodedata
from typing import Any


class ConstraintExtractor:
    """
    Extract structured technical constraints from English and Arabic
    industrial questions.
    """

    COMPONENT_ALIASES = {
        "stator": [
            "stator",
            "العضو الساكن",
            "العضو الثابت",
            "الاستاتور",
        ],
        "ring_spacer": [
            "ring spacer",
            "spacer ring",
            "حلقة المباعدة",
            "حلقة فاصلة",
        ],
        "terminal_box": [
            "terminal box",
            "علبة التوصيلات",
            "صندوق التوصيلات",
            "صندوق الأطراف",
        ],
        "rotor_shaft": [
            "rotor shaft",
            "عمود الدوران",
            "عمود الروتور",
            "عمود الدوار",
        ],
        "impeller": [
            "impeller",
            "المروحة",
            "الدافعة",
        ],
        "terminal_wire": [
            "terminal wire",
            "سلك التوصيل",
            "أسلاك التوصيل",
        ],
        "hazardous_location_wire_cover": [
            "hazardous location wire cover",
            "غطاء الأسلاك للمناطق الخطرة",
        ],
    }

    NUMBER = r"(\d+(?:\.\d+)?)"

    ARABIC_PHASE_NUMBERS = {
        "واحد": 1,
        "واحدة": 1,
        "اثنين": 2,
        "اثنتين": 2,
        "اثنان": 2,
        "اثنتان": 2,
        "ثلاثة": 3,
        "ثلاث": 3,
    }

    ENGLISH_PHASE_NUMBERS = {
        "one": 1,
        "single": 1,
        "two": 2,
        "three": 3,
    }

    def extract(self, question: str) -> dict[str, Any]:
        if not isinstance(question, str) or not question.strip():
            raise ValueError("Question must be a non-empty string.")

        text = unicodedata.normalize("NFKC", question)

        # Normalize Arabic and Persian digits.
        text = text.translate(
            str.maketrans(
                "٠١٢٣٤٥٦٧٨٩۰۱۲۳۴۵۶۷۸۹",
                "01234567890123456789",
            )
        )

        normalized = text.lower()
        constraints = {}

        # Horsepower.
        horsepower = re.search(
            self.NUMBER
            + r"\s*-?\s*(?:hp|horsepower|حصان)(?![a-z])",
            normalized,
        )

        if horsepower:
            constraints["horsepower"] = self._number(
                horsepower.group(1)
            )

        # Voltage.
        voltage = re.search(
            self.NUMBER
            + r"\s*(?:v|volt|volts|فولت)(?![a-z])",
            normalized,
        )

        if voltage:
            constraints["voltage"] = self._number(
                voltage.group(1)
            )

        # Numeric phase expressions.
        phase = re.search(
            r"(\d+)\s*[- ]?\s*"
            r"(?:phases?|طور|أطوار|اطوار|أوجه|اوجه)",
            normalized,
        )

        if phase:
            constraints["phase"] = int(phase.group(1))

        else:
            # English word-based phase expressions.
            english_phase_pattern = (
                r"\b("
                + "|".join(self.ENGLISH_PHASE_NUMBERS.keys())
                + r")\s*[- ]?\s*phase\b"
            )

            english_phase = re.search(
                english_phase_pattern,
                normalized,
            )

            if english_phase:
                constraints["phase"] = self.ENGLISH_PHASE_NUMBERS[
                    english_phase.group(1)
                ]

            else:
                # Arabic word-based phase expressions.
                arabic_phase_pattern = (
                    r"("
                    + "|".join(self.ARABIC_PHASE_NUMBERS.keys())
                    + r")\s+(?:طور|أطوار|اطوار)"
                )

                arabic_phase = re.search(
                    arabic_phase_pattern,
                    normalized,
                )

                if arabic_phase:
                    constraints["phase"] = self.ARABIC_PHASE_NUMBERS[
                        arabic_phase.group(1)
                    ]

                elif re.search(
                    r"ثلاثي\s+(?:الطور|الأوجه|الاوجه)"
                    r"|ثلاثية\s+(?:الطور|الأوجه|الاوجه)",
                    normalized,
                ):
                    constraints["phase"] = 3

                elif re.search(
                    r"أحادي\s+(?:الطور|الوجه)"
                    r"|احادي\s+(?:الطور|الوجه)",
                    normalized,
                ):
                    constraints["phase"] = 1

        # RPM.
        rpm = re.search(
            self.NUMBER
            + r"\s*(?:rpm|r/min|دورة\s*(?:في\s*)?الدقيقة)",
            normalized,
        )

        if rpm:
            constraints["rpm"] = self._number(rpm.group(1))

        # Component.
        for component, aliases in self.COMPONENT_ALIASES.items():
            if any(alias.lower() in normalized for alias in aliases):
                constraints["component"] = component
                break

        # Model identifier.
        # Supports labeled and unlabeled identifiers in Arabic and English.
        model_pattern = (
            r"(?<![A-Za-z0-9])"
            r"([A-Za-z][A-Za-z0-9]*(?:-[A-Za-z0-9]*)*)"
            r"(?![A-Za-z0-9])"
        )

        # Prefer identifiers following an explicit model label.
        labeled_model = re.search(
            r"(?:model|موديل|طراز)\s*[:#]?\s*"
            + model_pattern,
            normalized,
            re.IGNORECASE,
        )

        if labeled_model:
            constraints["model"] = labeled_model.group(1).upper()

        else:
            # Fallback for identifiers without an explicit model label.
            candidates = re.findall(
                model_pattern,
                normalized,
                re.IGNORECASE,
            )

            model_candidates = [
                candidate
                for candidate in candidates
                if len(candidate) >= 6
                and any(char.isalpha() for char in candidate)
                and any(char.isdigit() for char in candidate)
            ]

            if model_candidates:
                constraints["model"] = model_candidates[0].upper()

        return constraints

    @staticmethod
    def _number(value: str) -> int | float:
        number = float(value)

        if number.is_integer():
            return int(number)

        return number
