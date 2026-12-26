
import re
from typing import Any


class StructuredConstraintMatcher:

    NUMERIC_FIELDS = {"horsepower", "voltage", "phase", "rpm"}

    COMPONENT_FIELDS = {
        "stator": "B1_stator_part_number",
        "ring_spacer": "B2_ring_spacer_part_number",
        "terminal_box": "B3_terminal_box_part_number",
        "rotor_shaft": "B4_rotor_shaft_part_number",
        "impeller": "impeller_part_number",
        "terminal_wire": "terminal_wire_part_number",
        "hazardous_location_wire_cover":
            "hazardous_location_wire_cover_part_number",
    }

    MISSING_VALUES = {
        "",
        "—",
        "–",
        "-",
        "N/A",
        "NA",
        "NULL",
        "NONE",
    }

    def _unwrap_record(self, candidate: dict) -> dict:
        nested = candidate.get("document")

        if isinstance(nested, dict):
            return nested

        return candidate

    def _to_number(self, value: Any) -> float | None:
        if value is None or isinstance(value, bool):
            return None

        if isinstance(value, (int, float)):
            return float(value)

        text = str(value).strip().replace(",", "")
        match = re.search(r"-?\d+(?:\.\d+)?", text)

        if not match:
            return None

        return float(match.group())

    def _normalize_model(self, value: Any) -> str | None:
        if value is None:
            return None

        normalized = re.sub(r"\s+", "", str(value)).upper()
        return normalized or None

    def _get_attributes(self, candidate: dict) -> dict:
        record = self._unwrap_record(candidate)
        attributes = record.get("attributes", {})

        return attributes if isinstance(attributes, dict) else {}

    def _get_numeric_value(
        self,
        field: str,
        attributes: dict,
    ) -> float | None:

        if field == "horsepower":
            minimum = self._to_number(
                attributes.get("horsepower_min")
            )
            maximum = self._to_number(
                attributes.get("horsepower_max")
            )

            if minimum is not None and maximum is not None:
                return None

            value = attributes.get("horsepower")

            if value is None:
                value = attributes.get("horsepower_raw")

            return self._to_number(value)

        if field == "voltage":
            value = attributes.get("voltage")

            if value is not None:
                return self._to_number(value)

            voltage_phase = attributes.get("voltage_phase")

            if voltage_phase is not None:
                match = re.search(
                    r"(\d+(?:\.\d+)?)\s*/\s*(\d+)",
                    str(voltage_phase),
                )

                if match:
                    return float(match.group(1))

            return None

        if field == "phase":
            value = attributes.get("phase")

            if value is not None:
                return self._to_number(value)

            voltage_phase = attributes.get("voltage_phase")

            if voltage_phase is not None:
                match = re.search(
                    r"(\d+(?:\.\d+)?)\s*/\s*(\d+)",
                    str(voltage_phase),
                )

                if match:
                    return float(match.group(2))

            return None

        if field == "rpm":
            return self._to_number(attributes.get("rpm"))

        return None

    def _compare_component(
        self,
        component: str,
        attributes: dict,
    ) -> str:

        attribute_name = self.COMPONENT_FIELDS[component]

        if attribute_name not in attributes:
            return "mismatch"

        value = attributes.get(attribute_name)

        if value is None:
            return "unknown"

        normalized = str(value).strip().upper()

        if normalized in self.MISSING_VALUES:
            return "unknown"

        return "match"

    def _compare_constraint(
        self,
        field: str,
        expected: Any,
        attributes: dict,
    ) -> str:

        if field == "component":
            component = str(expected).strip().lower()

            if component not in self.COMPONENT_FIELDS:
                raise ValueError(
                    f"Unsupported component: {component}. "
                    f"Supported: {sorted(self.COMPONENT_FIELDS)}"
                )

            return self._compare_component(component, attributes)

        if field == "model":
            actual = self._normalize_model(
                attributes.get("model")
            )
            expected_model = self._normalize_model(expected)

            if actual is None:
                return "unknown"

            if expected_model is None:
                raise ValueError("Model constraint cannot be empty.")

            return (
                "match"
                if actual == expected_model
                else "mismatch"
            )

        if field not in self.NUMERIC_FIELDS:
            raise ValueError(f"Unsupported constraint: {field}")

        expected_number = self._to_number(expected)

        if expected_number is None:
            raise ValueError(
                f"Constraint '{field}' must be numeric."
            )

        if field == "horsepower":
            minimum = self._to_number(
                attributes.get("horsepower_min")
            )
            maximum = self._to_number(
                attributes.get("horsepower_max")
            )

            if minimum is not None and maximum is not None:
                if minimum > maximum:
                    minimum, maximum = maximum, minimum

                return (
                    "match"
                    if minimum <= expected_number <= maximum
                    else "mismatch"
                )

        actual = self._get_numeric_value(field, attributes)

        if actual is None:
            return "unknown"

        return (
            "match"
            if actual == expected_number
            else "mismatch"
        )

    def match(
        self,
        candidates: list[dict],
        constraints: dict,
    ) -> dict:

        if not isinstance(constraints, dict):
            raise TypeError("constraints must be a dictionary.")

        if not constraints:
            raise ValueError("At least one constraint is required.")

        supported_fields = (
            self.NUMERIC_FIELDS
            | {"model", "component"}
        )

        unsupported = set(constraints) - supported_fields

        if unsupported:
            raise ValueError(
                f"Unsupported constraints: {sorted(unsupported)}"
            )

        matches = []
        rejected = []
        uncertain = []

        for candidate in candidates:
            record = self._unwrap_record(candidate)
            attributes = self._get_attributes(candidate)

            statuses = {
                field: self._compare_constraint(
                    field,
                    expected,
                    attributes,
                )
                for field, expected in constraints.items()
            }

            result = {
                "record": record,
                "constraint_status": statuses,
            }

            if "mismatch" in statuses.values():
                rejected.append(result)

            elif "unknown" in statuses.values():
                uncertain.append(result)

            else:
                matches.append(result)

        return {
            "matches": matches,
            "rejected": rejected,
            "uncertain": uncertain,
            "total_candidates": len(candidates),
        }
