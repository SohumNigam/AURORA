"""
Visualize the wind.grib2 file used by the balloon predictor.

Opens three figures (and saves them as PNGs next to the script):
  1) wind map at one pressure level and time (speed colors + arrows)
  2) wind profile above your launch site: speed and direction vs altitude
  3) time-height plot of wind speed above your launch site

Run:  python view_grib.py
"""

import os

import matplotlib.pyplot as plt
import numpy as np
import xarray as xr

# ------------------------- settings -------------------------
FILENAME = "wind.grib2"
LAT, LON = 49.2, -121.9          # launch site
MAP_LEVEL = 300                  # hPa for the map
MAP_TIME_INDEX = 2               # which forecast time to show (0 = first)
PROFILE_TIME_INDEX = 2           # which forecast time for the profile
LAT_MIN, LAT_MAX = 25.0, 75.0    # map region
LON_MIN, LON_MAX = -180.0, -40.0
# -------------------------------------------------------------

os.chdir(os.path.dirname(os.path.abspath(__file__)))


def load():
    ds = xr.open_dataset(
        FILENAME, engine="cfgrib",
        backend_kwargs={"filter_by_keys": {"typeOfLevel": "isobaricInhPa"}, "indexpath": ""},
    )
    ds = ds.assign_coords(longitude=((ds.longitude + 180) % 360) - 180)
    ds = ds.sortby("longitude").sortby("latitude")
    if "step" in ds.dims:
        ds = ds.swap_dims({"step": "valid_time"}).sortby("valid_time")
    else:
        ds = ds.expand_dims("valid_time")
    return ds


def label(t):
    return np.datetime_as_string(t, unit="h") + " UTC"


def map_fig(ds):
    sub = ds.isel(valid_time=MAP_TIME_INDEX).sel(
        isobaricInhPa=MAP_LEVEL,
        latitude=slice(LAT_MIN, LAT_MAX),
        longitude=slice(LON_MIN, LON_MAX),
    )
    spd = np.hypot(sub.u, sub.v)
    fig, ax = plt.subplots(figsize=(11, 6))
    cf = ax.contourf(sub.longitude, sub.latitude, spd, levels=20, cmap="viridis")
    fig.colorbar(cf, label="Wind speed (m/s)")
    ax.streamplot(sub.longitude.values, sub.latitude.values,
                  sub.u.values, sub.v.values, color="white", linewidth=0.6, density=1.6)
    ax.plot(LON, LAT, "r*", markersize=16, label="Launch site")
    ax.set_title(f"Wind at {MAP_LEVEL} hPa  ({label(sub.valid_time.values)})")
    ax.set_xlabel("Longitude")
    ax.set_ylabel("Latitude")
    ax.legend(loc="lower left")
    fig.savefig("view_map.png", dpi=150, bbox_inches="tight")


def profile_fig(ds):
    pt = ds.interp(latitude=LAT, longitude=LON).isel(valid_time=PROFILE_TIME_INDEX)
    spd = np.hypot(pt.u, pt.v).values
    direction = np.degrees(np.arctan2(-pt.u, -pt.v)).values % 360   # direction wind comes FROM
    alt_km = pt.gh.values / 1000.0
    order = np.argsort(alt_km)

    fig, (a1, a2) = plt.subplots(1, 2, figsize=(9, 6), sharey=True)
    a1.plot(spd[order], alt_km[order], "o-")
    a1.set_xlabel("Wind speed (m/s)")
    a1.set_ylabel("Altitude (km)")
    a1.grid(alpha=0.3)
    a2.plot(direction[order], alt_km[order], "o-", color="tab:orange")
    a2.set_xlabel("Wind from (deg)")
    a2.set_xlim(0, 360)
    a2.set_xticks(range(0, 361, 90))
    a2.grid(alpha=0.3)
    for ax in (a1, a2):
        for lev, h in zip(pt.isobaricInhPa.values[order], alt_km[order]):
            ax.axhline(h, color="gray", lw=0.3)
    fig.suptitle(f"Wind above {LAT:.1f}N, {LON:.1f}E  ({label(pt.valid_time.values)})")
    fig.savefig("view_profile.png", dpi=150, bbox_inches="tight")


def time_height_fig(ds):
    pt = ds.interp(latitude=LAT, longitude=LON)
    spd = np.hypot(pt.u, pt.v)                       # (valid_time, level)
    alt_km = pt.gh.mean("valid_time").values / 1000.0
    order = np.argsort(alt_km)
    hours = (pt.valid_time.values - pt.valid_time.values[0]) / np.timedelta64(1, "h")

    fig, ax = plt.subplots(figsize=(10, 5))
    cf = ax.contourf(hours, alt_km[order], spd.values[:, order].T, levels=20, cmap="viridis")
    fig.colorbar(cf, label="Wind speed (m/s)")
    ax.set_xlabel(f"Hours after {label(pt.valid_time.values[0])}")
    ax.set_ylabel("Altitude (km)")
    ax.set_title(f"Wind speed over launch site vs time")
    fig.savefig("view_time_height.png", dpi=150, bbox_inches="tight")


if __name__ == "__main__":
    ds = load()
    print(ds)
    map_fig(ds)
    profile_fig(ds)
    if ds.sizes["valid_time"] > 1:
        time_height_fig(ds)
    print("Saved view_map.png, view_profile.png, view_time_height.png")
    plt.show()