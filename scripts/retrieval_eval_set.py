"""Notes and questions for scripts/eval_retrieval.py.

Fifteen notes about the bundled sample dataset (April to September 2026, four regions, three
product categories) and 63 questions, each with exactly one correct source. Several notes are
deliberately close to each other (two price changes, two outages, two store problems) so the
right one has to beat a near neighbour, not just any unrelated text.

Questions come in two kinds: "shared words" ones reuse the vocabulary of the answer, and
"paraphrase" ones are written to avoid it.
"""

NOTES = {
    "promo": ("West promotion ended", "The west region ran a 20% discount until the end of the quarter. "
                                     "When it stopped, west orders dropped while the other regions stayed flat."),
    "warehouse": ("North warehouse move", "The north warehouse moved to a new building in May and shipments were paused for a week."),
    "pricing": ("Software price increase", "Software licences went up 8% on 1 June for every customer."),
    "counter": ("Store traffic counter fault", "The visit counter in southern stores broke for two weeks, so store_visits under-counts that period."),
    "recall": ("Hardware recall", "A batch of hardware units sold in the east was recalled in June because of a faulty power supply. "
                                  "Every returned unit was refunded in full."),
    "competitor": ("Rival opened in the south", "A competing chain opened three shops in the south in July, and several regular customers switched to them."),
    "holiday": ("Public holiday closure", "The long public holiday in early September closed most offices, so business orders fell for four days."),
    "migration": ("Order system migration", "The order entry system was replaced on 15 May. Orders from that afternoon were logged twice, "
                                            "which created duplicate rows."),
    "currency": ("Hardware price rise from import costs", "A sharp fall in the exchange rate raised what we pay for imported parts in August, "
                                                           "so hardware prices were increased in the north and east."),
    "campaign": ("April email campaign", "An email campaign in April offered free delivery on service contracts and brought in many first-time buyers in the east."),
    "staffing": ("North store managers left", "Two north store managers left in July, and those shops opened for shorter hours for three weeks."),
    "storm": ("Storm closed east stores", "A severe storm shut the east stores for two days in late June."),
    "definition": ("How revenue is measured", "Revenue is recorded in US dollars and excludes tax and shipping charges."),
    "target": ("Quarterly sales target", "The target for the quarter was set 10% above last year, and the south team was the only one to reach it."),
    "training": ("Services team training week", "The whole services team attended a training week in August, so few consulting engagements were delivered."),
}

QUESTIONS = [
    # The first twelve are the original set, so earlier results stay comparable.
    ("shared words", "why did west orders drop after the discount ended", "note:promo"),
    ("shared words", "north warehouse shipments paused", "note:warehouse"),
    ("shared words", "software licence price increase", "note:pricing"),
    ("shared words", "store visit counter broke", "note:counter"),
    ("shared words", "discount rate column", "column:discount_rate"),
    ("shared words", "revenue values", "column:revenue"),
    ("shared words", "which product categories are there", "column:product_category"),
    ("shared words", "how many rows and columns does the dataset have", "dataset:summary"),
    ("paraphrase", "sales fell once the sale finished out west", "note:promo"),
    ("paraphrase", "deliveries stopped because the depot relocated", "note:warehouse"),
    ("paraphrase", "subscriptions became more expensive", "note:pricing"),
    ("paraphrase", "foot traffic numbers are wrong for shops in the south", "note:counter"),

    # Shared words
    ("shared words", "why was the hardware batch recalled", "note:recall"),
    ("shared words", "faulty power supply refund", "note:recall"),
    ("shared words", "competing chain opened shops in the south", "note:competitor"),
    ("shared words", "customers switched to the new shops", "note:competitor"),
    ("shared words", "public holiday closed offices in September", "note:holiday"),
    ("shared words", "orders logged twice after the order system was replaced", "note:migration"),
    ("shared words", "why are there duplicate rows", "note:migration"),
    ("shared words", "hardware prices increased in the north and east", "note:currency"),
    ("shared words", "exchange rate raised import costs", "note:currency"),
    ("shared words", "email campaign free delivery", "note:campaign"),
    ("shared words", "north store managers left", "note:staffing"),
    ("shared words", "storm shut the east stores", "note:storm"),
    ("shared words", "is revenue in US dollars", "note:definition"),
    ("shared words", "does revenue include tax and shipping", "note:definition"),
    ("shared words", "which team reached the quarterly sales target", "note:target"),
    ("shared words", "services team training week in August", "note:training"),
    ("shared words", "units column", "column:units"),
    ("shared words", "region column values", "column:region"),
    ("shared words", "order date range", "column:order_date"),
    ("shared words", "store visits column", "column:store_visits"),
    ("shared words", "what columns does the dataset contain", "dataset:summary"),

    # Paraphrases: little or no vocabulary in common with the answer
    ("paraphrase", "which items had to be taken back from buyers last summer", "note:recall"),
    ("paraphrase", "a defective component forced a product withdrawal", "note:recall"),
    ("paraphrase", "a rival retailer set up nearby and took our regulars", "note:competitor"),
    ("paraphrase", "why did southern sales slip in the middle of summer", "note:competitor"),
    ("paraphrase", "companies were shut for a long weekend and ordered less", "note:holiday"),
    ("paraphrase", "a bank holiday explains the dip at the start of autumn", "note:holiday"),
    ("paraphrase", "after switching software, some purchases were entered a second time", "note:migration"),
    ("paraphrase", "which records are repeated and why", "note:migration"),
    ("paraphrase", "a weaker currency made kit more expensive for us", "note:currency"),
    ("paraphrase", "why did the cost of equipment go up in two regions", "note:currency"),
    ("paraphrase", "a mailing offering shipping for nothing attracted new customers", "note:campaign"),
    ("paraphrase", "why did the east gain so many new buyers in spring", "note:campaign"),
    ("paraphrase", "branch supervisors quit and the shops closed earlier", "note:staffing"),
    ("paraphrase", "why were the northern outlets open fewer hours in July", "note:staffing"),
    ("paraphrase", "bad weather kept shops in the east shut for a couple of days", "note:storm"),
    ("paraphrase", "what happened to the eastern outlets at the end of June", "note:storm"),
    ("paraphrase", "are the money figures before or after sales tax", "note:definition"),
    ("paraphrase", "what currency are the takings shown in", "note:definition"),
    ("paraphrase", "who hit their goal for the quarter", "note:target"),
    ("paraphrase", "the goal was ten percent higher than the year before", "note:target"),
    ("paraphrase", "few consulting jobs were completed because staff were away learning", "note:training"),
    ("paraphrase", "why was service work so low in the summer", "note:training"),
    ("paraphrase", "what share of the price is taken off for customers", "column:discount_rate"),
    ("paraphrase", "how many shoppers walked into the shops", "column:store_visits"),
    ("paraphrase", "how much money did each order bring in", "column:revenue"),
    ("paraphrase", "how many items were sold in each order", "column:units"),
    ("paraphrase", "which area of the country is each sale from", "column:region"),
    ("paraphrase", "what kind of goods were bought", "column:product_category"),
    ("paraphrase", "on which day was each purchase made", "column:order_date"),
    ("paraphrase", "give me an overview of the whole table", "dataset:summary"),
]
