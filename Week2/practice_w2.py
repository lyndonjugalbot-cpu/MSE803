"""Week 2 practice: exploring delivery orders with pandas and matplotlib.

Based on DataAnalytics_class_Practice_Week2.py from the class repo
(nilfam/YOOBEE-DA). Run it with: python Week2/practice_w2.py
Each chart opens in its own window; close it to continue the script.
"""

import matplotlib.pyplot as plt
import pandas as pd

# Step 1: Create the data
# Eight orders, alternating between Standard and Express delivery.
# Order O05 has no recorded value (None becomes NaN in pandas).
orders = pd.DataFrame({
    "order": ["O01", "O02", "O03", "O04", "O05", "O06", "O07", "O08"],
    "method": ["Standard", "Express", "Standard", "Express",
               "Standard", "Express", "Standard", "Express"],
    "items": [1, 2, 3, 4, 2, 1, 4, 3],
    "value": [12, 23, 31, 38, None, 15, 42, 29],
    "delivery_days": [4, 1, 3, 2, 5, 2, 4, 1],
    "rating": ["Fair", "Excellent", "Good", "Good",
               "Poor", "Good", "Fair", "Excellent"],
    "late": ["Yes", "No", "No", "No", "Yes", "No", "Yes", "No"]
})

# Step 2: Inspect the data
print("STEP 2: INSPECT THE DATA")
print(orders.head())               # Show the first five rows
print(orders.dtypes)               # Check the type of each column
print(orders.isna().sum())         # Count missing values in each column
print(orders["value"].mean())      # Average the known order values

# "value" is float64, not int64, because NaN is a float in pandas.
# Text columns show as "str" in pandas 3 and "object" in older versions.
# mean() skips NaN by default, so the average uses 7 orders, not 8.

# Step 3: Compare delivery time by method
print("\nSTEP 3: DELIVERY TIME BY METHOD")
summary = orders.groupby("method")["delivery_days"].agg(
    ["count", "mean", "median", "std"]
)

print(summary.round(2))

summary["mean"].plot(kind="bar", rot=0)
plt.xlabel("Delivery method")
plt.ylabel("Mean delivery time (days)")
plt.title("Mean delivery time by method")
plt.show()

# Step 4: Relationship between item count and order value
print("\nSTEP 4: ITEMS AND ORDER VALUE")
# dropna() removes O05, because a correlation needs both values per order.
pairs = orders[["items", "value"]].dropna()

correlation = pairs["items"].corr(pairs["value"])

print("Orders with both values:", len(pairs))
print("Pearson correlation:", round(correlation, 3))

pairs.plot(kind="scatter", x="items", y="value")
plt.xlabel("Number of items")
plt.ylabel("Order value ($)")
plt.title("Item count and order value")
plt.show()

# Step 5 (extra): Lateness and ratings by method
# The class script does not use the "late" and "rating" columns.
# A crosstab counts how often each combination of values appears.
print("\nSTEP 5 (EXTRA): LATENESS AND RATINGS BY METHOD")
print(pd.crosstab(orders["method"], orders["late"]))
print(pd.crosstab(orders["method"], orders["rating"]))

# Interpretation
# Finding 1: One of the eight orders (O05) has no recorded value.
# The average order value of $27.14 and the correlation both use
# the seven orders that have a value. O05 is a Standard order that
# took 5 days, arrived late and was rated Poor.
#
# Finding 2: Express orders took 1.5 days on average and Standard
# orders took 4.0 days, so Standard deliveries took 2.5 days longer.
# The medians are the same as the means, and both groups have a
# small spread (std 0.58 and 0.82 days). No single unusual order
# explains the gap.
#
# Finding 3: The Pearson correlation between number of items and
# order value is 0.989. Orders with more items had higher values,
# and the scatter plot shows the points close to a straight line.
#
# Finding 4: Three of the four Standard orders were late, and no
# Express order was late. Express orders were rated Excellent or
# Good, while Standard orders were rated Fair, Good or Poor.
#
# Limitations: These are only eight orders (four per method), so the
# results describe this sample and are not firm conclusions about
# all orders. The correlation shows that items and value move
# together, but it does not on its own prove that one causes the
# other. The data also cannot show whether slower delivery is the
# reason for the lower ratings.
