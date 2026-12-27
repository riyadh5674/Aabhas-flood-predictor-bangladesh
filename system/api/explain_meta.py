"""Human-readable bilingual metadata for FULL_V2 features used in TreeSHAP explanations."""
from __future__ import annotations

# Mapping: feature_name -> (english_label, bengali_label, unit)
FEATURE_METADATA: dict[str, tuple[str, str, str]] = {
    "wl_mean": ("Daily mean water level", "দৈনিক গড় পানির স্তর", "m"),
    "wl_max": ("Daily peak water level", "দৈনিক সর্বোচ্চ পানির স্তর", "m"),
    "wl_min": ("Daily minimum water level", "দৈনিক সর্বনিম্ন পানির স্তর", "m"),
    "wl_first": ("Start-of-day water level", "দিনের শুরুর পানির স্তর", "m"),
    "wl_last": ("Latest water level", "সর্বশেষ পানির স্তর", "m"),
    "danger_level": ("Station danger level", "স্টেশনের বিপদসীমা", "m"),
    "n_readings": ("3-hourly readings count", "দৈনিক পর্যবেক্ষণ সংখ্যা", ""),
    "wl_dist_to_danger": ("Margin below danger level", "বিপদসীমা থেকে দূরত্ব", "m"),
    "wl_pct_danger": ("Water level % of danger", "বিপদসীমার শতাংশ", "ratio"),
    "wl_rise_1d": ("24 h water-level change", "২৪ ঘণ্টায় পানির স্তরের পরিবর্তন", "m"),
    "wl_rise_3d": ("3-day water-level change", "৩ দিনে পানির স্তরের পরিবর্তন", "m"),
    "wl_max_roll7": ("7-day peak water-level average", "৭ দিনের গড় সর্বোচ্চ স্তর", "m"),
    "wl_max_roll30": ("30-day peak water-level average", "৩০ দিনের গড় সর্বোচ্চ স্তর", "m"),
    "wl_exceed_days_30": ("Danger-exceedance days (30 d)", "৩০ দিনে বিপদসীমা অতিক্রম দিন", "days"),
    "precip_mm": ("Daily rainfall", "দৈনিক বৃষ্টিপাত", "mm"),
    "rain_1d": ("1-day rainfall", "১ দিনের বৃষ্টিপাত", "mm"),
    "rain_3d": ("3-day cumulative rainfall", "৩ দিনের মোট বৃষ্টিপাত", "mm"),
    "rain_7d": ("7-day cumulative rainfall", "৭ দিনের মোট বৃষ্টিপাত", "mm"),
    "rain_14d": ("14-day cumulative rainfall", "১৪ দিনের মোট বৃষ্টিপাত", "mm"),
    "rain_30d": ("30-day cumulative rainfall", "৩০ দিনের মোট বৃষ্টিপাত", "mm"),
    "rain_max_7d": ("7-day max daily rainfall", "৭ দিনে সর্বোচ্চ দৈনিক বৃষ্টি", "mm"),
    "wet_days_7": ("Wet days in last 7 days", "গত ৭ দিনে বৃষ্টির দিন", "days"),
    "api_09": ("Antecedent precipitation index (0.9)", "পূর্ববর্তী বৃষ্টি সূচক (০.৯)", ""),
    "api_07": ("Antecedent precipitation index (0.7)", "পূর্ববর্তী বৃষ্টি সূচক (০.৭)", ""),
    "tmax_c": ("Daily max temperature", "সর্বোচ্চ তাপমাত্রা", "°C"),
    "tmin_c": ("Daily min temperature", "সর্বনিম্ন তাপমাত্রা", "°C"),
    "doy_sin": ("Seasonal cycle (sin)", "মৌসুমি চক্র (sin)", ""),
    "doy_cos": ("Seasonal cycle (cos)", "মৌসুমি চক্র (cos)", ""),
    "nb3_rain_7d": ("Nearby 3-station 7 d rain", "নিকটবর্তী ৩ স্টেশনের ৭ দিনের বৃষ্টি", "mm"),
    "nb3_rain_14d": ("Nearby 3-station 14 d rain", "নিকটবর্তী ৩ স্টেশনের ১৪ দিনের বৃষ্টি", "mm"),
    "nb3_wl_pct_danger": ("Nearby 3-station water level ratio", "নিকটবর্তী ৩ স্টেশনের পানির অনুপাত", "ratio"),
    "nb5_rain_7d": ("Nearby 5-station 7 d rain", "নিকটবর্তী ৫ স্টেশনের ৭ দিনের বৃষ্টি", "mm"),
    "nb5_rain_14d": ("Nearby 5-station 14 d rain", "নিকটবর্তী ৫ স্টেশনের ১৪ দিনের বৃষ্টি", "mm"),
    "nb5_wl_pct_danger": ("Nearby 5-station water level ratio", "নিকটবর্তী ৫ স্টেশনের পানির অনুপাত", "ratio"),
    "nb3_n_wl_danger": ("Nearby 3 stations above danger", "নিকটবর্তী ৩ স্টেশনে বিপদসীমা অতিক্রম", "stations"),
    "nb5_n_wl_danger": ("Nearby 5 stations above danger", "নিকটবর্তী ৫ স্টেশনে বিপদসীমা অতিক্রম", "stations"),
    "up_rain7d_lag1": ("Upstream 7 d rain (lag 1 d)", "উজানে ৭ দিনের বৃষ্টি (১ দিন আগে)", "mm"),
    "up_rain7d_lag2": ("Upstream 7 d rain (lag 2 d)", "উজানে ৭ দিনের বৃষ্টি (২ দিন আগে)", "mm"),
    "up_wl_pct_danger_lag1": ("Upstream water level ratio (lag 1 d)", "উজানে পানির অনুপাত (১ দিন আগে)", "ratio"),
    "up_wl_pct_danger_lag2": ("Upstream water level ratio (lag 2 d)", "উজানে পানির অনুপাত (২ দিন আগে)", "ratio"),
    "ps_wet_top": ("Topsoil wetness", "উপরের মাটির আর্দ্রতা", ""),
    "ps_wet_root": ("Root-zone soil wetness", "মূল-স্তরের মাটির আর্দ্রতা", ""),
    "ps_wet_prof": ("Soil profile wetness", "সম্পূর্ণ মাটির আর্দ্রতা", ""),
    "ps_wet_top_anom": ("Topsoil wetness anomaly", "মাটির আর্দ্রতার বিচ্যুতি", ""),
    "ps_wet_root_anom": ("Root-zone wetness anomaly", "মূল-স্তরের আর্দ্রতা বিচ্যুতি", ""),
    "gf_up_ratio": ("Transboundary GloFAS discharge ratio", "সীমান্তপারের উজান প্রবাহ অনুপাত", "ratio"),
    "gf_up_rise3d": ("Transboundary 3 d discharge rise", "সীমান্তপারের ৩ দিনের প্রবাহ বৃদ্ধি", "m³/s"),
    "gf_up_accel": ("Transboundary discharge acceleration", "উজান প্রবাহের ত্বরণ", "m³/s"),
    "gf_near_dis": ("Nearest GloFAS river discharge", "নিকটতম গ্লোফাস নদী প্রবাহ", "m³/s"),
    "gf_near_dis_lag1": ("Nearest GloFAS discharge (lag 1 d)", "নিকটতম গ্লোফাস প্রবাহ (১ দিন আগে)", "m³/s"),
    "gf_near_dis_lag3": ("Nearest GloFAS discharge (lag 3 d)", "নিকটতম গ্লোফাস প্রবাহ (৩ দিন আগে)", "m³/s"),
    "elevation_m": ("Station elevation", "স্টেশনের উচ্চতা", "m"),
    "slope_deg": ("Terrain slope", "ভূমির ঢাল", "°"),
    "dist_to_coast_km": ("Distance to coast", "উপকূল থেকে দূরত্ব", "km"),
    "dist_river_km": ("Distance to nearest river", "নিকটতম নদী থেকে দূরত্ব", "km"),
    "dist_major_river_km": ("Distance to major river", "প্রধান নদী থেকে দূরত্ব", "km"),
    "river_density_10km_km_per_km2": ("River density (10 km)", "১০ কিমি ব্যাসার্ধে নদীর ঘনত্ব", "km/km²"),
    "n_river_lines_10km": ("River segments within 10 km", "১০ কিমির মধ্যে নদীর শাখা", ""),
    "river": ("River name", "নদীর নাম", ""),
    "basin": ("River basin", "নদী অববাহিকা", ""),
    "division": ("Division", "বিভাগ", ""),
    "district": ("District", "জেলা", ""),
    "upazilla": ("Upazila", "উপজেলা", ""),
    "lat": ("Latitude", "অক্ষাংশ", "°"),
    "lon": ("Longitude", "দ্রাঘিমাংশ", "°"),
    "ix_wet_top_x_slope": ("Soil wetness × slope interaction", "মাটির আর্দ্রতা × ঢাল", ""),
    "ix_wet_top_x_updis": ("Soil wetness × upstream discharge", "মাটির আর্দ্রতা × উজান প্রবাহ", ""),
    "ix_updis_x_wlrise": ("Upstream discharge × intra-day level", "উজান প্রবাহ × দৈনিক পানির স্তর", ""),
    "ix_api09_x_wet_top": ("Rain index × soil wetness", "বৃষ্টি সূচক × মাটির আর্দ্রতা", ""),
    "ix_updis14_x_api": ("14 d upstream discharge × rain index", "১৪ দিনের উজান প্রবাহ × বৃষ্টি সূচক", ""),
}


def describe_feature(name: str) -> tuple[str, str, str]:
    """Return ``(english_label, bengali_label, unit)`` for any FULL_V2 feature."""
    if name in FEATURE_METADATA:
        return FEATURE_METADATA[name]
    if name.startswith("wl_last_lag"):
        k = name.replace("wl_last_lag", "")
        return (f"Water level ({k} d ago)", f"পানির স্তর ({k} দিন আগে)", "m")
    if name.startswith("wl_max_lag"):
        k = name.replace("wl_max_lag", "")
        return (f"Peak water level ({k} d ago)", f"সর্বোচ্চ পানির স্তর ({k} দিন আগে)", "m")
    if name.startswith("gf_up_ratio_lag"):
        k = name.replace("gf_up_ratio_lag", "")
        return (f"GloFAS upstream ratio ({k} d ago)", f"গ্লোফাস উজান অনুপাত ({k} দিন আগে)", "ratio")
    if name.startswith("gf_up_ratio_"):
        w = name.replace("gf_up_ratio_", "")
        return (f"GloFAS upstream ratio ({w} avg)", f"গ্লোফাস উজান অনুপাত ({w} গড়)", "ratio")
    if name.startswith("gf_up_rise3d_lag"):
        k = name.replace("gf_up_rise3d_lag", "")
        return (f"GloFAS 3 d rise ({k} d ago)", f"গ্লোফাস ৩ দিনের বৃদ্ধি ({k} দিন আগে)", "m³/s")
    if name.startswith("ps_wet_"):
        pretty = name.replace("ps_wet_", "Soil wetness ").replace("_", " ")
        return (pretty, f"মাটির আর্দ্রতা ({name})", "")
    return (name.replace("_", " "), name, "")
