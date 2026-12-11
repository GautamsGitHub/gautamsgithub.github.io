---
layout: post
title: "Team performance from Transfermarkt data"
date: 2026-12-11 08:39:00 +0000
---

# Team performance from Transfermarkt data

*By Gautam with AI Assistant Claude*


```python
import os

import kagglehub
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import statsmodels.formula.api as smf

DATASET = "davidcariboo/player-scores"
path = kagglehub.dataset_download(DATASET)
```


```python
games = pd.read_csv(os.path.join(path, "games.csv"), usecols=[
    "game_id", "competition_id", "season", "date", "home_club_id", "away_club_id",
    "home_club_goals", "away_club_goals", "home_club_name", "away_club_name"],
    parse_dates=["date"],
).set_index("game_id")
assert games.index.is_unique
valuations = pd.read_csv(os.path.join(path, "player_valuations.csv"),
                         usecols=["player_id", "date", "market_value_in_eur"],
                         parse_dates=["date"]).sort_values("date")
lineups = pd.read_csv(os.path.join(path, "game_lineups.csv"),
                      usecols=["game_id", "player_id", "club_id", "type"])
players = pd.read_csv(os.path.join(path, "players.csv"), usecols=["player_id", "date_of_birth"],
                      parse_dates=["date_of_birth"]).set_index("player_id")
```


```python
# The English Premier League
COMPETITION_ID = "GB1"
SEASONS = [2023, 2024, 2025]

# The season used for some specific charts.
SEASON = 2025
```


```python
season_games = games[(games["competition_id"] == COMPETITION_ID)
                     & games["season"].isin(SEASONS)]
```

Reconstruct the points in the season from the dataset's goals.


```python
home_goals, away_goals = season_games["home_club_goals"], season_games["away_club_goals"]
home_points = np.select([home_goals > away_goals, home_goals == away_goals], [3, 1], default=0)
away_points = np.select([away_goals > home_goals, away_goals == home_goals], [3, 1], default=0)
points = pd.concat((
    pd.DataFrame({"season": season_games["season"],
                  "club_id": season_games["home_club_id"],
                  "club_name": season_games["home_club_name"],
                  "points": home_points}),
    pd.DataFrame({"season": season_games["season"],
                  "club_id": season_games["away_club_id"],
                  "club_name": season_games["away_club_name"],
                  "points": away_points}),
)).groupby(["season", "club_id"]).agg(club_name=("club_name", "first"),
                                      points=("points", "sum"))
```

For each player in a club in a season, get their valuation nearest the midpoint of the season and the number of times they started.


```python
dates = season_games.groupby("season")["date"]
midpoints = (dates.min() + (dates.max() - dates.min()) / 2).rename("midpoint")
```


```python
starters = (lineups[lineups["type"] == "starting_lineup"]
            .merge(season_games["season"], left_on="game_id", right_index=True)
            .groupby(["season", "club_id", "player_id"]).size().rename("starts").reset_index()
            .join(midpoints, on="season"))
starters = pd.merge_asof(
    starters.sort_values("midpoint"),
    valuations.rename(columns={"date": "value_date"}),
    left_on="midpoint",
    right_on="value_date",
    by="player_id",
    direction="nearest",
)
assert starters["starts"].sum() == len(season_games) * 2 * 11
print(f"{len(starters)} club-player rows, "
      f"{starters['market_value_in_eur'].isna().sum()} with no valuation")
```

    1476 club-player rows, 1 with no valuation


## 11 Most Frequent

To focus on the players who actually played a lot of games and to make it simpler to compare the stats across clubs, we will narrow each club down to their 11 most frequent starters. (Most frequent 11s are not necessarily an actual 11 the club frequently (or ever) put out.)

- **total_value**: the sum of the 11 market values (EUR).
- **value_std**: the standard deviation of the 11 market values (EUR).
- **mean_age**: the mean age of the 11 at the season midpoint (years).
- **age_std**: the standard deviation of the 11 ages at the season midpoint (years).



```python
most_frequent_11 = (starters.sort_values(["starts", "market_value_in_eur"], ascending=False)
         .groupby(["season", "club_id"]).head(11))
assert (most_frequent_11.groupby(["season", "club_id"]).size() == 11).all()
assert most_frequent_11["market_value_in_eur"].notna().all(), "one of the 11 most frequent has no valuation"

clubs = points.join(most_frequent_11.groupby(["season", "club_id"])["market_value_in_eur"].agg(
    total_value=lambda v: v.sum(skipna=False),
    value_std=lambda v: v.std(skipna=False),
))

most_frequent_11 = most_frequent_11.join(players, on="player_id")
assert most_frequent_11["date_of_birth"].notna().all(), "one of the 11 most frequent has no date of birth"
most_frequent_11["age"] = (most_frequent_11["midpoint"] - most_frequent_11["date_of_birth"]).dt.days / 365.25
clubs["mean_age"] = most_frequent_11.groupby(["season", "club_id"])["age"].mean()
clubs["age_std"] = most_frequent_11.groupby(["season", "club_id"])["age"].std()
```

### 2025 season points and most frequent 11 total value, value standard deviation, mean age and age standard deviation by club


```python
# The one season used for the table and charts below.
season_clubs = clubs.loc[SEASON]
season_most_frequent_11 = most_frequent_11[most_frequent_11["season"] == SEASON]
season_clubs.sort_values("points", ascending=False)
```




<div>
<style scoped>
    .dataframe tbody tr th:only-of-type {
        vertical-align: middle;
    }

    .dataframe tbody tr th {
        vertical-align: top;
    }

    .dataframe thead th {
        text-align: right;
    }
</style>
<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>club_name</th>
      <th>points</th>
      <th>total_value</th>
      <th>value_std</th>
      <th>mean_age</th>
      <th>age_std</th>
    </tr>
    <tr>
      <th>club_id</th>
      <th></th>
      <th></th>
      <th></th>
      <th></th>
      <th></th>
      <th></th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>11</th>
      <td>Arsenal FC</td>
      <td>85</td>
      <td>800000000.0</td>
      <td>3.258555e+07</td>
      <td>26.881712</td>
      <td>2.420145</td>
    </tr>
    <tr>
      <th>281</th>
      <td>Manchester City</td>
      <td>78</td>
      <td>745000000.0</td>
      <td>4.681472e+07</td>
      <td>26.277145</td>
      <td>3.143802</td>
    </tr>
    <tr>
      <th>985</th>
      <td>Manchester United</td>
      <td>71</td>
      <td>431000000.0</td>
      <td>2.456753e+07</td>
      <td>27.092776</td>
      <td>4.510727</td>
    </tr>
    <tr>
      <th>405</th>
      <td>Aston Villa</td>
      <td>65</td>
      <td>315000000.0</td>
      <td>1.714802e+07</td>
      <td>28.917678</td>
      <td>2.998645</td>
    </tr>
    <tr>
      <th>31</th>
      <td>Liverpool FC</td>
      <td>60</td>
      <td>680000000.0</td>
      <td>3.217396e+07</td>
      <td>27.163213</td>
      <td>4.548431</td>
    </tr>
    <tr>
      <th>989</th>
      <td>AFC Bournemouth</td>
      <td>57</td>
      <td>297000000.0</td>
      <td>1.501999e+07</td>
      <td>24.678240</td>
      <td>2.837226</td>
    </tr>
    <tr>
      <th>289</th>
      <td>Sunderland AFC</td>
      <td>54</td>
      <td>179000000.0</td>
      <td>5.569397e+06</td>
      <td>26.527285</td>
      <td>3.772816</td>
    </tr>
    <tr>
      <th>1148</th>
      <td>Brentford FC</td>
      <td>53</td>
      <td>306000000.0</td>
      <td>7.332369e+06</td>
      <td>24.731504</td>
      <td>2.337355</td>
    </tr>
    <tr>
      <th>1237</th>
      <td>Brighton &amp; Hove Albion</td>
      <td>53</td>
      <td>318000000.0</td>
      <td>1.564260e+07</td>
      <td>25.702445</td>
      <td>4.705570</td>
    </tr>
    <tr>
      <th>631</th>
      <td>Chelsea FC</td>
      <td>52</td>
      <td>660000000.0</td>
      <td>3.266190e+07</td>
      <td>25.337316</td>
      <td>1.650551</td>
    </tr>
    <tr>
      <th>931</th>
      <td>Fulham FC</td>
      <td>52</td>
      <td>200000000.0</td>
      <td>8.072400e+06</td>
      <td>29.194201</td>
      <td>3.030808</td>
    </tr>
    <tr>
      <th>29</th>
      <td>Everton FC</td>
      <td>49</td>
      <td>221000000.0</td>
      <td>1.300350e+07</td>
      <td>28.811151</td>
      <td>4.287336</td>
    </tr>
    <tr>
      <th>762</th>
      <td>Newcastle United</td>
      <td>49</td>
      <td>461000000.0</td>
      <td>2.505376e+07</td>
      <td>27.186361</td>
      <td>3.913621</td>
    </tr>
    <tr>
      <th>399</th>
      <td>Leeds United</td>
      <td>47</td>
      <td>157200000.0</td>
      <td>5.835316e+06</td>
      <td>27.560699</td>
      <td>2.808935</td>
    </tr>
    <tr>
      <th>873</th>
      <td>Crystal Palace</td>
      <td>45</td>
      <td>377000000.0</td>
      <td>1.373383e+07</td>
      <td>26.604443</td>
      <td>2.517732</td>
    </tr>
    <tr>
      <th>703</th>
      <td>Nottingham Forest</td>
      <td>44</td>
      <td>363000000.0</td>
      <td>1.875100e+07</td>
      <td>26.265198</td>
      <td>3.365510</td>
    </tr>
    <tr>
      <th>148</th>
      <td>Tottenham Hotspur</td>
      <td>41</td>
      <td>447000000.0</td>
      <td>1.603916e+07</td>
      <td>26.929003</td>
      <td>2.277965</td>
    </tr>
    <tr>
      <th>379</th>
      <td>West Ham United</td>
      <td>39</td>
      <td>246000000.0</td>
      <td>9.468608e+06</td>
      <td>26.857072</td>
      <td>3.669100</td>
    </tr>
    <tr>
      <th>1132</th>
      <td>Burnley FC</td>
      <td>22</td>
      <td>139250000.0</td>
      <td>9.077632e+06</td>
      <td>27.744882</td>
      <td>5.041516</td>
    </tr>
    <tr>
      <th>543</th>
      <td>Wolverhampton Wanderers</td>
      <td>20</td>
      <td>172250000.0</td>
      <td>1.168240e+07</td>
      <td>25.786572</td>
      <td>3.755741</td>
    </tr>
  </tbody>
</table>
</div>



### Points by total value (2025)


```python
fit = smf.ols("points ~ total_value", data=season_clubs, missing="raise").fit()
print(f"R²        = {fit.rsquared:.4f}")
print(f"intercept = {fit.params['Intercept']:.1f} points")
print(f"slope     = {fit.params['total_value'] * 1e8:.1f} points per EUR 100m of total value")
```

    R²        = 0.4598
    intercept = 31.9 points
    slope     = 5.3 points per EUR 100m of total value



```python
ax = sns.regplot(x=season_clubs["total_value"] / 1e6, y=season_clubs["points"],
                 line_kws=dict(color="black"))
# seaborn shows a 95% band by default
ax.set_xlabel("total value (EUR m)")
ax.set_ylabel("Points")
sns.despine()
```



![png](/assets/images/transfermarkt-team-performance/team-performance-from-transfermarkt-data_16_0.png)



### Points by total value and age with 3 seasons of data



```python
value_only = smf.ols("points ~ total_value", data=clubs, missing="raise").fit()
value_age = smf.ols("points ~ total_value + mean_age", data=clubs, missing="raise").fit()
# Share of the variation in points left over after value that age explains.
age_partial_r2 = (value_age.rsquared - value_only.rsquared) / (1 - value_only.rsquared)
low, high = value_age.conf_int().loc["mean_age"]

print(f"R², value alone         = {value_only.rsquared:.4f}")
print(f"R², value and mean age  = {value_age.rsquared:.4f}")
print(f"partial R² of mean age  = {age_partial_r2:.2%}")
print(f"slope for value         = {value_age.params['total_value'] * 1e8:.1f} points per EUR 100m of total value")
print(f"slope for mean age      = {value_age.params['mean_age']:.1f} points per year "
      f"(95% interval {low:.1f} to {high:.1f})")
```

    R², value alone         = 0.5781
    R², value and mean age  = 0.6174
    partial R² of mean age  = 9.33%
    slope for value         = 7.0 points per EUR 100m of total value
    slope for mean age      = 2.8 points per year (95% interval 0.5 to 5.1)



```python
value, age = clubs["total_value"] / 1e6, clubs["mean_age"]
grid_value, grid_age = np.meshgrid(np.linspace(value.min(), value.max(), 20),
                                   np.linspace(age.min(), age.max(), 20))
plane = value_age.predict(pd.DataFrame({"total_value": grid_value.ravel() * 1e6,
                                        "mean_age": grid_age.ravel()}))

fig = plt.figure(figsize=(8, 6.5))
ax = fig.add_subplot(projection="3d")
ax.plot_surface(grid_value, grid_age, plane.to_numpy().reshape(grid_value.shape),
                color="gray", alpha=0.25, linewidth=0)
# Stems run from each club-season to the fitted plane: the residuals.
for xi, yi, zi, fi in zip(value, age, clubs["points"], value_age.fittedvalues):
    ax.plot([xi, xi], [yi, yi], [fi, zi], color="gray", linewidth=0.8)
for season in SEASONS:
    ax.scatter(value[season], age[season], clubs.loc[season, "points"], s=30,
               depthshade=False, label=season)
ax.set_xlabel("total value (EUR m)")
ax.set_ylabel("Mean age")
ax.set_zlabel("Points")
ax.view_init(elev=18, azim=-125)
ax.set_box_aspect(None, zoom=0.88)
ax.legend(title="Season")
fig.tight_layout()
```



![png](/assets/images/transfermarkt-team-performance/team-performance-from-transfermarkt-data_19_0.png)



Valuation by itself misses that the valuations from Transfermarkt include worth for potential of a player which makes younger players more valuable even if their results right now aren't as good.
So adding age to the regression improves the fit.

### Value standard deviation by total value (2025)


```python
fit = smf.ols("value_std ~ total_value", data=season_clubs, missing="raise").fit()
print(f"R²        = {fit.rsquared:.4f}")
print(f"intercept = {fit.params['Intercept']:,.0f} EUR")
print(f"slope     = {fit.params['total_value']:.3g} EUR of std per EUR of total value")
```

    R²        = 0.8589
    intercept = -1,000,328 EUR
    slope     = 0.0506 EUR of std per EUR of total value



```python
ax = sns.regplot(x=season_clubs["total_value"] / 1e6, y=season_clubs["value_std"] / 1e6, ci=None,
                 line_kws=dict(color="black"))
ax.set_xlabel("total value (EUR m)")
ax.set_ylabel("value standard deviation (EUR m)")
sns.despine()
```



![png](/assets/images/transfermarkt-team-performance/team-performance-from-transfermarkt-data_23_0.png)



There aren't cases of valuable teams with low standard deviation or teams with high standard deviation and low value. If there were, it would be interesting to see how they fare for points.

Nonetheless, later we will see if we can read an affect on points from the small deviations in standard deviation from the standard deviation predicted by the total value.

### Distribution of values within teams


```python
# Arsenal, Brighton, Burnley in their club colours.
EXAMPLES = {11: "#EF0107", 1237: "#0057B8", 1132: "#6C1D45"}

# Each club gets its own scale: the smallest round bin width that keeps it to
# at most 18 bars, with edges on multiples of that width.
BIN_WIDTHS = (1, 2, 2.5, 5, 10, 20, 25, 50)
MAX_BINS = 18

fig, axes = plt.subplots(1, 3, figsize=(12, 3.6), sharey=True)
for ax, (club_id, color) in zip(axes, EXAMPLES.items()):
    values = season_most_frequent_11.loc[season_most_frequent_11["club_id"] == club_id, "market_value_in_eur"] / 1e6
    width = next(w for w in BIN_WIDTHS if values.max() // w + 1 <= MAX_BINS)
    edges = [i * width for i in range(int(values.max() // width) + 2)]

    sns.histplot(x=values, bins=edges, color=color, alpha=1, edgecolor="white", ax=ax)
    ax.set_xlim(0, edges[-1])
    ax.set_title(f"{season_clubs.loc[club_id, 'club_name']}  (EUR {width:g}m bins)", loc="left")
    ax.set_xlabel("Market value at midpoint (EUR m)")
    ax.set_ylabel("Players in the 11 most frequent")
    ax.yaxis.get_major_locator().set_params(integer=True)
sns.despine(fig=fig)
fig.tight_layout()
```



![png](/assets/images/transfermarkt-team-performance/team-performance-from-transfermarkt-data_26_0.png)



We will not look further into the shape of distribution of values within teams here.

### Seeing what affects points

Linear regressions with some metrics of spread of value and age


```python
MODELS = {"R²: points by total value": "points ~ total_value",
          "R²: points by total value and mean age": "points ~ total_value + mean_age",
          "R²: points by value standard deviation": "points ~ value_std",
          "R²: value standard deviation by total value": "value_std ~ total_value"}

pd.DataFrame({name: {season: smf.ols(formula, data=clubs.loc[season],
                                     missing="raise").fit().rsquared
                     for season in SEASONS}
              for name, formula in MODELS.items()}).rename_axis("season").round(4)
```




<div>
<style scoped>
    .dataframe tbody tr th:only-of-type {
        vertical-align: middle;
    }

    .dataframe tbody tr th {
        vertical-align: top;
    }

    .dataframe thead th {
        text-align: right;
    }
</style>
<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>R²: points by total value</th>
      <th>R²: points by total value and mean age</th>
      <th>R²: points by value standard deviation</th>
      <th>R²: value standard deviation by total value</th>
    </tr>
    <tr>
      <th>season</th>
      <th></th>
      <th></th>
      <th></th>
      <th></th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>2023</th>
      <td>0.8693</td>
      <td>0.8940</td>
      <td>0.6817</td>
      <td>0.7902</td>
    </tr>
    <tr>
      <th>2024</th>
      <td>0.4186</td>
      <td>0.4801</td>
      <td>0.3735</td>
      <td>0.6982</td>
    </tr>
    <tr>
      <th>2025</th>
      <td>0.4598</td>
      <td>0.4877</td>
      <td>0.3937</td>
      <td>0.8589</td>
    </tr>
  </tbody>
</table>
</div>



There is positive correlation between total value, value spread and points. We will check if value spread is actually contributing anything once total value has been taken into account.

### Does value spread add anything?


```python
fit = smf.ols("points ~ total_value + mean_age + value_std", data=clubs, missing="raise").fit()
# Share of the variation in points left over after value and age that std explains.
partial_r2 = (fit.rsquared - value_age.rsquared) / (1 - value_age.rsquared)
low, high = fit.conf_int().loc["value_std"] * 1e7

print(f"R², value and age        = {value_age.rsquared:.4f}")
print(f"R², value, age and std   = {fit.rsquared:.4f}")
print(f"partial R² of std        = {partial_r2:.2%}")
print(f"slope for std            = {fit.params['value_std'] * 1e7:.1f} points per EUR 10m of std "
      f"(95% interval {low:.1f} to {high:.1f})")
```

    R², value and age        = 0.6174
    R², value, age and std   = 0.6180
    partial R² of std        = 0.15%
    slope for std            = -0.8 points per EUR 10m of std (95% interval -6.6 to 4.9)



```python
points_left = value_age.resid
std_left = smf.ols("value_std ~ total_value + mean_age", data=clubs, missing="raise").fit().resid / 1e6
line = np.linspace(std_left.min(), std_left.max(), 2)

fig, ax = plt.subplots(figsize=(8, 5.5))
for season in SEASONS:
    ax.scatter(std_left[season], points_left[season], label=season)
ax.plot(line, line * 1e6 * fit.params["value_std"], color="black",
        label=f"Slope {fit.params['value_std'] * 1e7:.1f} points per EUR 10m "
              f"(partial R² {partial_r2:.2%})")
ax.axhline(0, color="gray", linewidth=0.8)
ax.set_xlabel("value standard deviation beyond what value and age predict (EUR m)")
ax.set_ylabel("Points beyond what value and age predict")
ax.legend(frameon=False, loc="lower left", bbox_to_anchor=(0, 1), ncol=2)
sns.despine()
fig.tight_layout()
```



![png](/assets/images/transfermarkt-team-performance/team-performance-from-transfermarkt-data_33_0.png)



Value spread isn't telling us much about points that the total value (which often is high when the spread is high) isn't.

### Does age spread add anything?


```python
clubs["age_adjusted_value"] = value_age.fittedvalues  # points predicted from value and mean age

spread_check = smf.ols("age_std ~ age_adjusted_value", data=clubs, missing="raise").fit()
print(f"R²    = {spread_check.rsquared:.4f}")
print(f"slope = {spread_check.params['age_adjusted_value'] * 10:.2f} years of age std per 10 predicted points")
```

    R²    = 0.0398
    slope = -0.13 years of age std per 10 predicted points



```python
adjusted = np.linspace(clubs["age_adjusted_value"].min(), clubs["age_adjusted_value"].max(), 2)

fig, ax = plt.subplots(figsize=(8, 5.5))
for season in SEASONS:
    ax.scatter(clubs.loc[season, "age_adjusted_value"], clubs.loc[season, "age_std"], label=season)
ax.plot(adjusted, spread_check.predict(pd.DataFrame({"age_adjusted_value": adjusted})), color="black",
        label=f"Linear fit (R² {spread_check.rsquared:.4f})")
ax.set_xlabel("Age-adjusted value (points predicted from value and mean age)")
ax.set_ylabel("Age standard deviation (years)")
ax.legend(frameon=False, loc="lower left", bbox_to_anchor=(0, 1), ncol=2)
sns.despine()
fig.tight_layout()
```



![png](/assets/images/transfermarkt-team-performance/team-performance-from-transfermarkt-data_37_0.png)



There is weak negative correlation between age-adjusted value and age standard deviation. There are a variety of age standard deviations at a variety of age-adjusted values. We will check if age standard variation tells us something about points that age and value miss.


```python
full = smf.ols("points ~ total_value + mean_age + age_std", data=clubs, missing="raise").fit()
# Share of the variation in points left over after value and age that age std explains.
age_std_partial_r2 = (full.rsquared - value_age.rsquared) / (1 - value_age.rsquared)
low, high = full.conf_int().loc["age_std"]

print(f"partial R² of age std = {age_std_partial_r2:.2%}")
print(f"slope for age std     = {full.params['age_std']:.3f} points per year of age standard deviation "
      f"(95% interval {low:.3f} to {high:.3f})")
# Null hypothesis: age spread has no effect on points once value and mean age are accounted for.
print(f"p-value (null: no effect of age spread beyond value and mean age) = {full.pvalues['age_std']:.2f}")
```

    partial R² of age std = 0.08%
    slope for age std     = 0.360 points per year of age standard deviation (95% interval -2.958 to 3.679)
    p-value (null: no effect of age spread beyond value and mean age) = 0.83



```python
points_left = value_age.resid
age_std_left = smf.ols("age_std ~ total_value + mean_age", data=clubs, missing="raise").fit().resid
line = np.linspace(age_std_left.min(), age_std_left.max(), 2)

fig, ax = plt.subplots(figsize=(8, 5.5))
for season in SEASONS:
    ax.scatter(age_std_left[season], points_left[season], label=season)
ax.plot(line, line * full.params["age_std"], color="black",
        label=f"Slope {full.params['age_std']:.3f} points per year "
              f"(partial R² {age_std_partial_r2:.2%})")
ax.axhline(0, color="gray", linewidth=0.8)
ax.set_xlabel("Age standard deviation beyond what value and age predict (years)")
ax.set_ylabel("Points beyond what value and age predict")
ax.legend(frameon=False, loc="lower left", bbox_to_anchor=(0, 1), ncol=2)
sns.despine()
fig.tight_layout()
```



![png](/assets/images/transfermarkt-team-performance/team-performance-from-transfermarkt-data_40_0.png)



Age standard deviation doesn't tell us much about points that age-adjusted value didn't.
