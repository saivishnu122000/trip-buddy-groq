"""Pure trip-cost arithmetic, kept free of LLM/DB/UI imports so it is easy to test."""

import math

ROOM_CAPACITY = 2  # one room fits 2 people


def trip_cost(travel_cost_per_person: float, room_price_per_night: float,
              daily_spend_per_person: float, people: int, nights: int,
              budget_per_person: float = 0) -> dict:
    """Cost per person for a group trip.

    Rooms are shared (2 per room) and the room cost is split across the whole group.
    Travel is a return trip per person. A negative money_left_per_person means over budget.
    """
    if people < 1 or nights < 1:
        return {"error": "people and nights must be at least 1"}
    rooms_needed = math.ceil(people / ROOM_CAPACITY)
    stay_share = round(rooms_needed * room_price_per_night * nights / people, 2)
    food_and_fun = round(daily_spend_per_person * nights, 2)
    total = round(travel_cost_per_person + stay_share + food_and_fun, 2)
    result = {
        "rooms_needed": rooms_needed,
        "stay_share_per_person": stay_share,
        "food_and_fun_per_person": food_and_fun,
        "total_per_person": total,
    }
    if budget_per_person and budget_per_person > 0:
        result["within_budget"] = total <= budget_per_person
        result["money_left_per_person"] = round(budget_per_person - total, 2)
    return result
