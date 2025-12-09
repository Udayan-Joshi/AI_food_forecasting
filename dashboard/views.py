from datetime import date

from django.shortcuts import render
from django.http import HttpRequest

from .ml_utils import forecast_for_day, chatbot_answer


def dashboard_view(request: HttpRequest):
    context = {
        "forecast_results": None,
        "ingredients": None,
        "chat_answer": None,
        "today": date.today().isoformat(),
    }

    if request.method == "POST":
        # Check which form was submitted
        if "forecast_submit" in request.POST:
            # Forecast form
            date_str = request.POST.get("date", "")
            temperature = float(request.POST.get("temperature", 30.0))
            is_holiday = request.POST.get("is_holiday") == "on"
            is_event = request.POST.get("is_event") == "on"
            menu_items_raw = request.POST.get("menu_items", "")
            menu_items = [m.strip() for m in menu_items_raw.split(",") if m.strip()]

            if date_str and menu_items:
                demand, ingredients_df = forecast_for_day(
                    date_str=date_str,
                    menu_items=menu_items,
                    temperature=temperature,
                    is_holiday=is_holiday,
                    is_event=is_event,
                )
                context["forecast_results"] = demand
                context["ingredients"] = ingredients_df.to_dict(orient="records")

            context["date"] = date_str
            context["temperature"] = temperature
            context["is_holiday_checked"] = is_holiday
            context["is_event_checked"] = is_event
            context["menu_items_text"] = menu_items_raw

        elif "chat_submit" in request.POST:
            # Chatbot form
            question = request.POST.get("question", "")
            answer = chatbot_answer(question) if question.strip() else ""
            context["chat_question"] = question
            context["chat_answer"] = answer

    return render(request, "dashboard/dashboard.html", context)

