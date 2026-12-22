# Data description

All tables are **SYNTHETIC** and created by `src/data_generator.py` with random seed 42.

## data/products.csv

One row per product (60 rows).

| Column | Type | Meaning | Value range |
|---|---|---|---|
| `product_id` | integer | Unique product identifier (primary key) | 1 to 60 |
| `product_name` | string | Fictional brand and item name, unique | e.g. brand `Nordly`, `Kumo` + item `Kettle`, `Tent` |
| `category` | string | Product category | `Electronics`, `Kitchen`, `Sports`, `Home` (15 products each) |
| `price` | float | List price in an unspecified currency | 10.99 to 199.99, limits depend on category |

Price limits by category: Electronics 15.99 to 199.99, Kitchen 20.99 to 149.99, Sports 10.99 to 119.99, Home 15.99 to 179.99.

## data/reviews.csv

One row per review (5000 rows).

| Column | Type | Meaning | Value range |
|---|---|---|---|
| `review_id` | integer | Unique review identifier (primary key), in date order | 1 to 5000 |
| `product_id` | integer | Reviewed product (foreign key to `products.product_id`) | 1 to 60 |
| `review_date` | string (ISO date) | Date of the review | 2024-01-01 to 2025-12-31 |
| `rating` | integer | Star rating | 1 to 5 |
| `sentiment` | string | Label derived from `rating` | `negative` (1-2), `neutral` (3), `positive` (4-5) |
| `review_text` | string | English review assembled from sentence templates | free text, not necessarily unique |
| `verified_purchase` | string | Whether the purchase is marked as verified | `yes`, `no` |
| `helpful_votes` | integer | Number of "helpful" votes | 0 to 50 |

## How the data is generated

- Each product has a hidden quality level that shifts its ratings. It is not saved.
- Review popularity differs between products.
- The text is built to match the rating. Ratings 1-2 and 4-5 may include one opposing remark, and 3-star reviews are mixed or lukewarm.
- Each non-neutral rating has a 3% chance of being mirrored (1↔5, 2↔4) after the text is written. This imitates labelling mistakes, and no column marks these rows.
- `verified_purchase` and `helpful_votes` are random and independent of the rating, so no real pattern should be read into them.
