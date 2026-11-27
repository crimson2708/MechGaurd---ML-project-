from django import forms

from .model import FIELDS


class ReadingForm(forms.Form):
    product = forms.ChoiceField(
        label="Product type", choices=[("L", "L"), ("M", "M"), ("H", "H")]
    )

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        for key, _, label, unit in FIELDS:
            self.fields[key] = forms.FloatField(
                label=label, min_value=0, max_value=1_000_000_000,
                widget=forms.NumberInput(attrs={"step": "any", "inputmode": "decimal"}),
            )
            self.fields[key].unit = unit

    def readings(self):
        return {
            "Type": self.cleaned_data["product"],
            **{column: self.cleaned_data[key] for key, column, _, _ in FIELDS},
        }
