"""Synthetic data for the Museum Reach dashboard (Chicago).

Everything here is made up EXCEPT the ZIP codes, neighborhood names and their
approximate centre points, which are real places (coordinates are rough).
Museums are coded by type and area so synthetic figures are not read as
facts about any real institution.
Family counts, visits and guard briefings are synthetic. Built-in patterns:
  - visit rates fall with distance from the museum and are lower in ZIPs with
    higher (synthetic) access barriers
  - exhibitions whose contracted guards were briefed early draw more visits and
    more return visits from high-barrier ZIPs
  - guard turnover means some guards join mid-run and are never briefed

Usage: python generate_reach_data.py OUTPUT_DIR
"""
import sys, os, math
import numpy as np
import pandas as pd

rng = np.random.default_rng(37)
out = sys.argv[1] if len(sys.argv) > 1 else "reach_data"
os.makedirs(out, exist_ok=True)

# city, zip, neighborhood, lat, lon, barrier (0 low .. 1 high, synthetic)
Z = [
 ("Chicago","60601","Loop",41.886,-87.622,.05),("Chicago","60611","Streeterville",41.895,-87.620,.05),
 ("Chicago","60610","Near North",41.904,-87.634,.1),("Chicago","60614","Lincoln Park",41.922,-87.652,.05),
 ("Chicago","60657","Lakeview",41.940,-87.652,.1),("Chicago","60640","Uptown",41.972,-87.662,.35),
 ("Chicago","60626","Rogers Park",42.009,-87.669,.4),("Chicago","60625","Lincoln Square",41.971,-87.703,.25),
 ("Chicago","60618","Avondale",41.947,-87.703,.3),("Chicago","60647","Logan Square",41.921,-87.701,.25),
 ("Chicago","60622","Wicker Park",41.902,-87.683,.1),("Chicago","60639","Belmont Cragin",41.921,-87.756,.65),
 ("Chicago","60634","Portage Park",41.946,-87.806,.4),("Chicago","60651","Humboldt Park",41.902,-87.741,.7),
 ("Chicago","60644","Austin",41.881,-87.757,.85),("Chicago","60624","Garfield Park",41.880,-87.722,.85),
 ("Chicago","60612","Near West Side",41.880,-87.688,.4),("Chicago","60623","Little Village",41.849,-87.717,.75),
 ("Chicago","60608","Pilsen",41.849,-87.669,.5),("Chicago","60616","Chinatown",41.845,-87.625,.35),
 ("Chicago","60609","Back of the Yards",41.812,-87.653,.75),("Chicago","60632","Brighton Park",41.810,-87.712,.7),
 ("Chicago","60629","Chicago Lawn",41.775,-87.711,.75),("Chicago","60636","West Englewood",41.776,-87.669,.9),
 ("Chicago","60621","Englewood",41.776,-87.639,.9),("Chicago","60653","Bronzeville",41.820,-87.612,.5),
 ("Chicago","60615","Hyde Park",41.802,-87.602,.2),("Chicago","60637","Woodlawn",41.781,-87.604,.6),
 ("Chicago","60649","South Shore",41.763,-87.570,.7),("Chicago","60619","Chatham",41.744,-87.605,.6),
 ("Chicago","60620","Auburn Gresham",41.741,-87.654,.8),("Chicago","60617","South Chicago",41.725,-87.556,.8),
 ("Chicago","60628","Roseland",41.693,-87.624,.85),("Chicago","60643","Beverly",41.700,-87.663,.3),
]
zips = pd.DataFrame(Z, columns=["city","zip","neighborhood","lat","lon","barrier"])
zips["families_with_children"] = (rng.uniform(2500, 9000, len(zips)) * (1 + .6 * zips.barrier)).round(-1).astype(int)

# Museums are coded: type of museum and area only. Positions are approximate.
MUSEUMS = {"Chicago": [("Museum A (natural history, Museum Campus)",41.866,-87.617),("Museum B (art, the Loop)",41.880,-87.624),("Museum C (science, Hyde Park)",41.791,-87.583)]}
TITLES = ["Rivers and the City","Light Studies","Hidden Workshops","Ancient Oceans","Home Made","Signal and Noise",
          "Neighborhood Portraits","Built to Last","Small Wonders","The Long Table","Field Notes","Open Studio"]

def km(a1, o1, a2, o2):
    r = math.pi / 180
    x = (o2 - o1) * r * math.cos((a1 + a2) * r / 2); y = (a2 - a1) * r
    return 6371 * math.hypot(x, y)

ex_rows, vis_rows, guard_rows = [], [], []
eid = 0
for city, mus in MUSEUMS.items():
    starts = pd.date_range("2024-01-15", "2025-10-15", periods=12)
    titles = rng.permutation(TITLES)[:12]
    for k, (start, title) in enumerate(zip(starts, titles)):
        eid += 1
        m, mlat, mlon = mus[k % 3]
        weeks = int(rng.integers(10, 20))
        # guard roster: contractors, turnover mid-run
        n_guards = int(rng.integers(28, 46))
        effort = rng.uniform(.25, 1.0)  # how seriously briefing is run for this show
        briefed_days = []
        for g in range(n_guards):
            joined_mid = rng.random() < .3  # turnover
            start_day = int(rng.integers(1, weeks * 7)) if joined_mid else 0
            briefed = rng.random() < (effort * (.55 if joined_mid else 1))
            day = start_day + int(rng.gamma(2, 6 * (1.3 - effort))) if briefed else None
            guard_rows.append([f"EX{eid:02d}", f"G{eid:02d}{g:03d}", "Contractor", joined_mid, briefed,
                               None if day is None else max(day - (0 if joined_mid else 0), 0)])
            briefed_days.append(day)
        share = np.mean([d is not None and d <= 14 for d in briefed_days])  # briefed within 2 weeks of opening/joining
        draw = rng.uniform(.8, 1.3)
        ex_rows.append([f"EX{eid:02d}", city, m, title, start.date().isoformat(),
                        (start + pd.Timedelta(weeks=weeks)).date().isoformat(), n_guards])
        for z in zips[zips.city == city].itertuples():
            d = km(z.lat, z.lon, mlat, mlon)
            rate = 22 * draw * math.exp(-d / 14) * (1 - .75 * z.barrier) * (1 + 2.2 * share * z.barrier)  # per 1,000 families
            rate *= weeks / 14
            fam_visits = int(rng.poisson(max(rate * z.families_with_children / 1000, .1)))
            ret_p = min(.08 + .25 * share * (.5 + z.barrier) * rng.uniform(.8, 1.2), .6)
            vis_rows.append([f"EX{eid:02d}", z.zip, fam_visits, int(rng.binomial(fam_visits, ret_p)),
                             int(rng.poisson(fam_visits * .35 * (1 - .5 * z.barrier) + .5))])

zips.drop(columns="barrier").to_csv(f"{out}/zip_codes.csv", index=False)
pd.DataFrame(ex_rows, columns=["exhibition_id","city","museum","title","opens","closes","guards_on_roster"]).to_csv(f"{out}/exhibitions.csv", index=False)
pd.DataFrame(vis_rows, columns=["exhibition_id","zip","family_visits","family_return_visits","adult_only_visits"]).to_csv(f"{out}/visits_by_zip.csv", index=False)
pd.DataFrame(guard_rows, columns=["exhibition_id","guard_id","employment","joined_during_run","briefed","days_to_briefing"]).to_csv(f"{out}/guard_briefings.csv", index=False)
print("wrote 4 files to", out)
