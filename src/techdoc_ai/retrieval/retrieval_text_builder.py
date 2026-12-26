
class RetrievalTextBuilder:
    """
    Builds bilingual retrieval representations for structured
    industrial records while preserving original record attributes.
    """

    MOTOR_FIELD_LABELS = {
        "horsepower": {
            "en": "Horsepower",
            "ar": "القدرة بالحصان",
        },
        "horsepower_raw": {
            "en": "Original horsepower value",
            "ar": "قيمة القدرة الأصلية",
        },
        "voltage": {
            "en": "Voltage in volts",
            "ar": "الجهد الكهربائي بالفولت",
        },
        "phase": {
            "en": "Number of electrical phases",
            "ar": "عدد الأطوار الكهربائية",
        },
        "rpm": {
            "en": "Rotational speed in RPM",
            "ar": "سرعة الدوران دورة في الدقيقة",
        },
        "B1_stator_part_number": {
            "en": "B1 stator part number",
            "ar": "رقم جزء العضو الساكن B1",
        },
        "B2_ring_spacer_part_number": {
            "en": "B2 ring spacer part number",
            "ar": "رقم جزء الحلقة أو المباعد B2",
        },
        "B3_terminal_box_part_number": {
            "en": "B3 terminal box part number",
            "ar": "رقم جزء صندوق التوصيلات B3",
        },
        "B4_rotor_shaft_part_number": {
            "en": "B4 rotor shaft part number",
            "ar": "رقم جزء الدوار أو العمود B4",
        },
    }

    PAGE9_FIELD_LABELS = {
        "model": {
            "en": "Motor model",
            "ar": "طراز المحرك",
        },
        "model_family": {
            "en": "Motor model family",
            "ar": "عائلة طراز المحرك",
        },
        "horsepower": {
            "en": "Horsepower",
            "ar": "القدرة بالحصان",
        },
        "voltage_phase": {
            "en": "Voltage and electrical phases",
            "ar": "الجهد الكهربائي وعدد الأطوار",
        },
        "rpm": {
            "en": "Rotational speed in RPM",
            "ar": "سرعة الدوران دورة في الدقيقة",
        },
        "impeller_part_number": {
            "en": "Impeller part number",
            "ar": "رقم جزء المروحة",
        },
        "balance": {
            "en": "Balance specification",
            "ar": "مواصفة الاتزان",
        },
        "terminal_wire_part_number": {
            "en": "Terminal wire part number",
            "ar": "رقم جزء سلك التوصيلات",
        },
        "hazardous_location_wire_cover_part_number": {
            "en": "Hazardous location wire cover part number",
            "ar": "رقم جزء غطاء الأسلاك للمواقع الخطرة",
        },
    }

    PARTS_FIELD_LABELS = {
        "quantity": {
            "en": "Quantity",
            "ar": "الكمية",
        },
        "description": {
            "en": "Part description",
            "ar": "وصف الجزء",
        },
        "part_number": {
            "en": "Part number",
            "ar": "رقم الجزء",
        },
        "item_number": {
            "en": "Item number",
            "ar": "رقم البند",
        },
    }

    @staticmethod
    def _has_value(value):
        return value is not None and str(value).strip() != ""

    def _build_labeled_text(self, attributes, labels):
        english_parts = []
        arabic_parts = []

        for field, field_labels in labels.items():
            value = attributes.get(field)

            if not self._has_value(value):
                continue

            value = str(value).strip()

            english_parts.append(
                f"{field_labels['en']}: {value}"
            )

            arabic_parts.append(
                f"{field_labels['ar']}: {value}"
            )

        english_text = " ".join(english_parts)
        arabic_text = " ".join(arabic_parts)

        return english_text, arabic_text

    def build_motor_text(self, attributes):
        english_text, arabic_text = self._build_labeled_text(
            attributes,
            self.MOTOR_FIELD_LABELS
        )

        return (
            "ENGLISH: Motor configuration. "
            + english_text
            + "\nARABIC: بيانات تكوين المحرك. "
            + arabic_text
        )

    def build_page9_motor_text(self, attributes):
        english_text, arabic_text = self._build_labeled_text(
            attributes,
            self.PAGE9_FIELD_LABELS
        )

        return (
            "ENGLISH: Motor configuration. "
            + english_text
            + "\nARABIC: بيانات تكوين المحرك. "
            + arabic_text
        )

    def build_parts_text(self, attributes):
        english_text, arabic_text = self._build_labeled_text(
            attributes,
            self.PARTS_FIELD_LABELS
        )

        return (
            "ENGLISH: Industrial parts list. "
            + english_text
            + "\nARABIC: قائمة الأجزاء الصناعية. "
            + arabic_text
        )

    def build(self, record):
        table_id = record.get("table_id", "")
        attributes = record.get("attributes", {})

        if table_id == "page_8_table_4":
            return self.build_motor_text(attributes)

        if table_id in {
            "page_9_table_1",
            "page_9_table_2",
        }:
            return self.build_page9_motor_text(attributes)

        if table_id in {
            "page_8_table_1",
            "page_8_table_2",
            "page_8_table_3",
        }:
            return self.build_parts_text(attributes)

        return record.get("content", "")
