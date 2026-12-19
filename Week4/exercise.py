"""Week 4 exercise: three charts from the world happiness dataset.

Each chart answers one question from the lecture slides:
  Q1. Which countries score highest and lowest on happiness, and how do they
      compare to the group average?
  Q2. Does higher GDP per capita correspond to higher happiness, and where
      does life expectancy fit in?
  Q3. If GDP isn't driving happiness here, which variables actually correlate
      with one another?

Run it with:  python Week4/exercise.py
The three charts are saved as PNG files next to this script.
"""

import textwrap
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Patch


# ---------- Setup ----------

folder = Path(__file__).parent
df = pd.read_csv(folder / "world_happiness_dataset.csv")

# Colours: one blue and one orange to highlight, grey for everything else
BLUE = "#257de0"
ORANGE = "#f47230"
GREY = "#c2c2c2"
TEXT = "#191919"
SOFT_TEXT = "#666666"
GRID = "#e7e7e7"

plt.rcParams["font.size"] = 10
plt.rcParams["text.color"] = TEXT
plt.rcParams["axes.labelcolor"] = SOFT_TEXT
plt.rcParams["xtick.color"] = SOFT_TEXT
plt.rcParams["ytick.color"] = SOFT_TEXT


def add_titles(fig, title, subtitle):
    # The title states the main finding, the subtitle says what is plotted
    fig.text(0.02, 0.96, title, fontsize=13, fontweight="bold", va="top")
    fig.text(0.02, 0.91, subtitle, fontsize=10, color=SOFT_TEXT, va="top")


def clean_axes(ax):
    # Remove the box around the chart so the data stands out
    for side in ["top", "right", "left", "bottom"]:
        ax.spines[side].set_visible(False)
    ax.tick_params(length=0)


def nice(name):
    # "GDP_per_Capita" -> "GDP per Capita"
    return name.replace("_", " ")


def save(fig, filename):
    fig.savefig(folder / filename, dpi=150, facecolor="white")
    print(f"  Saved {filename}")


# ---------- Q1: highest and lowest happiness vs the group average ----------
# Bar chart, because we are comparing one number across categories (countries).

ranked = df.sort_values("Happiness_Score")  # lowest first, so highest is on top
average = df["Happiness_Score"].mean()
above_average = (df["Happiness_Score"] > average).sum()

highest = ranked.iloc[-1]
lowest = ranked.iloc[0]

print("Q1: highest and lowest happiness")
print(f"  Group average: {average:.2f}")
print(f"  Highest: {highest['Country']} ({highest['Happiness_Score']:.2f})")
print(f"  Lowest:  {lowest['Country']} ({lowest['Happiness_Score']:.2f})")
print(f"  Countries above the average: {above_average} of {len(df)}")

# Bottom three orange, top three blue, the rest grey
colours = [GREY] * len(ranked)
colours[:3] = [ORANGE] * 3
colours[-3:] = [BLUE] * 3

fig, ax = plt.subplots(figsize=(9, 7.5))
ax.barh(ranked["Country"], ranked["Happiness_Score"], color=colours, height=0.65)

# Dashed line for the group average
ax.plot([average, average], [-0.6, len(ranked) - 0.4], color=SOFT_TEXT,
        linewidth=1.5, linestyle=(0, (6, 4)))
ax.text(average, len(ranked) - 0.2, f"Group average {average:.2f}",
        color=SOFT_TEXT, ha="center", va="bottom")

# Only label the six highlighted bars, the axis covers the rest
for position, score in enumerate(ranked["Happiness_Score"]):
    if position < 3 or position >= len(ranked) - 3:
        ax.text(score + 0.08, position, f"{score:.2f}", va="center")

ax.set_xlabel("Happiness score")
ax.set_xlim(0, 8)
ax.set_ylim(-0.6, len(ranked) + 0.8)
ax.xaxis.grid(True, color=GRID, linewidth=1)
ax.set_axisbelow(True)
clean_axes(ax)
ax.legend(
    handles=[Patch(color=BLUE, label="Three highest"),
             Patch(color=ORANGE, label="Three lowest"),
             Patch(color=GREY, label="Other countries")],
    loc="lower right", frameon=False,
)

add_titles(
    fig,
    f"{highest['Country']} is the happiest country and {lowest['Country']} the least happy",
    f"Happiness score by country. {above_average} of {len(df)} countries are above the group average of {average:.2f}.",
)
fig.subplots_adjust(left=0.17, right=0.96, top=0.85, bottom=0.08)
save(fig, "chart1_happiness_ranking.png")


# ---------- Q2: GDP per capita vs happiness, with life expectancy ----------
# Scatter plot, because we are looking for a relationship between two numbers.
# Colour adds the third variable (life expectancy): darker means longer lives.

r_gdp = df["GDP_per_Capita"].corr(df["Happiness_Score"])
r_life = df["Healthy_Life_Expectancy"].corr(df["Happiness_Score"])

print("\nQ2: GDP per capita vs happiness")
print(f"  Correlation, GDP and happiness:             {r_gdp:.2f}")
print(f"  Correlation, life expectancy and happiness: {r_life:.2f}")

# One-colour scale from light blue (short lives) to dark blue (long lives)
blues = LinearSegmentedColormap.from_list("blues", ["#b6d5f8", "#257de0", "#0e3d7e"])

fig, ax = plt.subplots(figsize=(9, 7))
points = ax.scatter(
    df["GDP_per_Capita"], df["Happiness_Score"],
    c=df["Healthy_Life_Expectancy"], cmap=blues,
    s=130, edgecolor="white", linewidth=2, zorder=3,
)
colour_bar = fig.colorbar(points, ax=ax, pad=0.02)
colour_bar.set_label("Healthy life expectancy (years)")
colour_bar.outline.set_visible(False)
colour_bar.ax.tick_params(length=0)

# Trend line: a flat line means GDP tells us almost nothing about happiness
slope, intercept = np.polyfit(df["GDP_per_Capita"], df["Happiness_Score"], 1)
x_line = np.array([df["GDP_per_Capita"].min(), df["GDP_per_Capita"].max()])
ax.plot(x_line, slope * x_line + intercept, color=SOFT_TEXT, linewidth=1.5,
        linestyle=(0, (6, 4)), zorder=2)
ax.text(x_line[0], slope * x_line[0] + intercept + 0.08, f"Trend line (r = {r_gdp:.2f})",
        color=SOFT_TEXT, ha="left", va="bottom")

# Name every country (there are only 20 points). A few labels sit to the left
# of or below their point so they do not overlap a neighbour.
label_on_left = ["United States", "Germany", "France"]
label_below = ["South Africa"]

for _, row in df.iterrows():
    offset, align = (8, 5), "left"
    if row["Country"] in label_on_left:
        offset, align = (-8, 5), "right"
    if row["Country"] in label_below:
        offset = (8, -12)
    ax.annotate(row["Country"], (row["GDP_per_Capita"], row["Happiness_Score"]),
                xytext=offset, textcoords="offset points", ha=align,
                fontsize=8, color=SOFT_TEXT)

ax.set_xlabel("GDP per capita")
ax.set_ylabel("Happiness score")
ax.grid(True, color=GRID, linewidth=1)
ax.set_axisbelow(True)
clean_axes(ax)

add_titles(
    fig,
    "Richer countries are not happier in this dataset",
    f"GDP per capita vs happiness score (r = {r_gdp:.2f}). "
    f"Life expectancy is only weakly linked to happiness (r = {r_life:.2f}).",
)
fig.subplots_adjust(left=0.08, right=1.0, top=0.85, bottom=0.09)
save(fig, "chart2_gdp_vs_happiness.png")


# ---------- Q3: which variables correlate with one another? ----------
# Heatmap, because it shows every pair of variables in one view.

corr = df.drop(columns="Country").corr()

# Each pair appears twice in the table (A-B and B-A), so keep the lower half
# only and leave out the diagonal (every variable has r = 1 with itself).
lower_half = np.tril(np.ones(corr.shape, dtype=bool), k=-1)
pairs = corr.where(lower_half).iloc[1:, :-1]

# Strongest pair, ignoring the sign
strongest = pairs.abs().stack().idxmax()
strongest_r = pairs.loc[strongest]
happiness_links = corr["Happiness_Score"].drop("Happiness_Score")
top_happiness = happiness_links.abs().idxmax()

print("\nQ3: correlations between the variables")
print(corr.round(2).to_string())
print(f"  Strongest pair: {nice(strongest[1])} and {nice(strongest[0])} (r = {strongest_r:.2f})")
print(f"  Strongest link with happiness: {nice(top_happiness)} (r = {happiness_links[top_happiness]:.2f})")

# Two-colour scale: blue for negative, red for positive, grey for no link
blue_red = LinearSegmentedColormap.from_list("blue_red", ["#1757ac", "#efefef", "#dc3c3d"])

row_labels = [nice(name) for name in pairs.index]
column_labels = [textwrap.fill(nice(name), 12) for name in pairs.columns]

fig, ax = plt.subplots(figsize=(9, 7.5))
image = ax.imshow(pairs, cmap=blue_red, vmin=-1, vmax=1)

# Write the correlation value in each cell
for i in range(pairs.shape[0]):
    for j in range(pairs.shape[1]):
        value = pairs.iloc[i, j]
        if pd.notna(value):
            is_strongest = (pairs.index[i], pairs.columns[j]) == strongest
            ax.text(j, i, f"{value:.2f}", ha="center", va="center",
                    color="white" if abs(value) > 0.5 else TEXT,
                    fontweight="bold" if is_strongest else "normal")

ax.set_xticks(range(len(column_labels)))
ax.set_xticklabels(column_labels)
ax.set_yticks(range(len(row_labels)))
ax.set_yticklabels(row_labels)

# Thin white gaps between the cells
ax.set_xticks(np.arange(len(column_labels) + 1) - 0.5, minor=True)
ax.set_yticks(np.arange(len(row_labels) + 1) - 0.5, minor=True)
ax.grid(which="minor", color="white", linewidth=2)
ax.tick_params(which="minor", length=0)
clean_axes(ax)

colour_bar = fig.colorbar(image, ax=ax, pad=0.02, shrink=0.8)
colour_bar.set_label("Correlation (r): -1 opposite, 0 no link, +1 together")
colour_bar.outline.set_visible(False)
colour_bar.ax.tick_params(length=0)

add_titles(
    fig,
    "Most variables are only weakly related to each other",
    f"Correlation between each pair of variables. The strongest is "
    f"{nice(strongest[1])} vs {nice(strongest[0])} (r = {strongest_r:.2f}).",
)
fig.subplots_adjust(left=0.2, right=1.0, top=0.85, bottom=0.1)
save(fig, "chart3_correlation_heatmap.png")

plt.show()
