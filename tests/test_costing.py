import pytest

from trip_costing import trip_cost

# Goa from Bengaluru: travel 2800, room 3000/night, daily spend 1500
GOA = dict(travel_cost_per_person=2800, room_price_per_night=3000, daily_spend_per_person=1500)


def test_even_group_splits_rooms_evenly():
    r = trip_cost(**GOA, people=4, nights=3)
    assert r["rooms_needed"] == 2
    assert r["stay_share_per_person"] == 4500   # 2 rooms * 3000 * 3 nights / 4
    assert r["food_and_fun_per_person"] == 4500
    assert r["total_per_person"] == 11800


def test_odd_group_rounds_rooms_up():
    r = trip_cost(**GOA, people=5, nights=3)
    assert r["rooms_needed"] == 3
    assert r["stay_share_per_person"] == 5400   # 3 rooms * 3000 * 3 / 5
    assert r["total_per_person"] == 12700


def test_solo_traveller_pays_a_full_room():
    r = trip_cost(**GOA, people=1, nights=2)
    assert r["rooms_needed"] == 1
    assert r["stay_share_per_person"] == 6000


def test_no_budget_keys_when_budget_not_given():
    r = trip_cost(**GOA, people=4, nights=3)
    assert "within_budget" not in r and "money_left_per_person" not in r


def test_within_budget():
    r = trip_cost(**GOA, people=4, nights=3, budget_per_person=12000)
    assert r["within_budget"] is True
    assert r["money_left_per_person"] == 200


def test_over_budget_gives_negative_money_left():
    r = trip_cost(**GOA, people=5, nights=3, budget_per_person=12000)
    assert r["within_budget"] is False
    assert r["money_left_per_person"] == -700


def test_exact_budget_counts_as_within():
    r = trip_cost(**GOA, people=4, nights=3, budget_per_person=11800)
    assert r["within_budget"] is True
    assert r["money_left_per_person"] == 0


@pytest.mark.parametrize("people,nights", [(0, 3), (4, 0), (-1, 2), (2, -5)])
def test_invalid_inputs_return_error(people, nights):
    assert "error" in trip_cost(**GOA, people=people, nights=nights)
