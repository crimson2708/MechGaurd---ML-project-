from django.shortcuts import render
from django.urls import path
from django.views.decorators.http import require_http_methods

from .forms import ReadingForm
from .model import FIELDS, load_model, predict


@require_http_methods(["GET", "POST"])
def dashboard(request):
    try:
        bundle, _ = load_model()
    except FileNotFoundError:
        return render(request, "dashboard.html", {"setup_required": True}, status=503)

    preset = request.GET.get("example", "failure")
    if preset not in bundle["examples"]:
        preset = "failure"

    if request.method == "POST":
        form = ReadingForm(request.POST)
        result = predict(form.readings()) if form.is_valid() else None
        preset = None
    else:
        reading = bundle["examples"][preset]
        form = ReadingForm(initial={
            "product": reading["Type"],
            **{key: reading[column] for key, column, _, _ in FIELDS},
        })
        result = predict(reading)

    return render(request, "dashboard.html", {
        "form": form, "result": result, "preset": preset, "metrics": bundle["metrics"],
    })


urlpatterns = [path("", dashboard, name="dashboard")]
