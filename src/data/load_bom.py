"""Loader for the Schneider BOM (material shares and masses per product).

Three versions exist:
- the BOM_Materials sheet of RM_Prices_XHEC_Challenge_v1.xlsx (20 Nov, default);
- the BOM_Materials sheet of RM_Prices_XHEC_Challenge.xlsx (18 Nov);
- bom_materials.csv (12 Nov).
"""

import re  # read the share written in a BOM label

import pandas as pd  # read the BOM tables

import config  # paths, BOM version and assumptions

VERSION_FILES = {"xlsx_20nov": "bom_xlsx_20nov", "xlsx": "bom_xlsx", "csv": "bom_csv"}
COMMODITY_PLASTICS = ("PE ", "PVC ", "PP ")  # label starts of the commodity-plastic rows (20 Nov)


def read_bom_table(version):
    """Return the raw BOM table of one version ('xlsx_20nov', 'xlsx' or 'csv'), without the total rows."""
    if version not in VERSION_FILES:
        raise ValueError(f"Unknown BOM version: {version}")
    path = config.RAW_FILES[VERSION_FILES[version]]
    if version == "csv":
        table = pd.read_csv(path)
    else:
        table = pd.read_excel(path, sheet_name="BOM_Materials")
    keep = []
    for _, row in table.iterrows():
        keep.append(row["product_ref"] in config.PRODUCT_IDS)
    return table[keep].reset_index(drop=True)


def unlabelled_carbon_share():
    """Share of RM6's "Carbon steel (to confirm)" row, as written in its label in the 12 Nov csv ("~NN%").

    Used for the row "Carbon steel (to confirm)" of the older BOM versions (18 Nov xlsx and 12 Nov csv).
    """
    table = read_bom_table("csv")
    label = table.loc[table["material_family"] == "Carbon steel (to confirm)", "material_label_source"].iloc[0]
    return float(re.search(r"~\s*(\d+(?:\.\d+)?)\s*%", str(label)).group(1)) / 100


def material_key(row):
    """Map one BOM row to the key used in config.BOM_LEVEL_SERIES, or a special tag."""
    family = str(row["material_family"])
    label = str(row["material_label_source"])
    if family == "To confirm":
        return "UNLABELLED"
    if family == "Other":
        return "OTHER"
    if "PET" in label:
        return "PET"
    if "PBT" in label:
        return "PBT"
    if "ETP" in label:
        return "ETP"
    if "Epoxy" in label:
        return "Epoxy"
    if label.startswith(COMMODITY_PLASTICS):
        return "Commodity plastic"
    return family


def merge_same_key(components):
    """One component per key: rows priced on the same series are added up (masses and shares).

    The cost code keeps one column per key, so two rows with the same key would
    otherwise overwrite each other (several plastics priced on one series).
    """
    merged = {}
    for component in components:
        key = component["key"]
        if key not in merged:
            merged[key] = dict(component)
            continue
        merged[key]["mass_kg"] = merged[key]["mass_kg"] + component["mass_kg"]
        merged[key]["share"] = merged[key]["share"] + component["share"]
        merged[key]["label"] = merged[key]["label"] + " + " + component["label"]
    return list(merged.values())  # a dict keeps insertion order: first appearance of each key


def build_components(version, log):
    """Return {product_id: list of component dicts} for the chosen BOM version.

    Each component has: label, key, level_series, share, mass_kg, kind
    (kind = 'priced' or 'flat'). Total product mass is implied from the rows that
    have both a share and a mass. Mass that cannot be priced (Other + unlabelled
    slices) becomes one 'flat' component.
    """
    table = read_bom_table(version)
    products = {}

    for product_ref in config.PRODUCT_IDS:
        product_id = config.PRODUCT_IDS[product_ref]
        rows = table[table["product_ref"] == product_ref]

        # 1. Implied total mass from rows with share and mass
        share_sum = 0.0
        mass_sum = 0.0
        for _, row in rows.iterrows():
            if pd.notna(row["share_pct"]) and pd.notna(row["mass_kg"]):
                share_sum = share_sum + float(row["share_pct"])
                mass_sum = mass_sum + float(row["mass_kg"])
        total_mass = mass_sum / share_sum

        # 2. Priced components
        components = []
        priced_mass = 0.0
        for _, row in rows.iterrows():
            key = material_key(row)
            if key in ["UNLABELLED", "OTHER"]:
                continue
            if key == "Carbon steel (to confirm)":
                share = unlabelled_carbon_share()
                mass = share * total_mass
            else:
                share = float(row["share_pct"])
                mass = float(row["mass_kg"])
            component = {
                "label": str(row["material_label_source"]),
                "key": key,
                "level_series": config.BOM_LEVEL_SERIES[key],
                "share": share,
                "mass_kg": mass,
                "kind": "priced",
            }
            components.append(component)
            priced_mass = priced_mass + mass

        components = merge_same_key(components)

        # 3. Flat component = everything that cannot be priced
        flat_mass = total_mass - priced_mass
        components.append({
            "label": "Other + unlabelled slices (held flat)",
            "key": "FLAT",
            "level_series": None,
            "share": flat_mass / total_mass,
            "mass_kg": flat_mass,
            "kind": "flat",
        })
        products[product_id] = components

        log.append(("bom", f"[{version}] {product_id}: implied total mass {total_mass:.1f} kg, priced {priced_mass:.1f} kg ({priced_mass / total_mass:.1%}), flat {flat_mass:.1f} kg."))
    return products


def log_version_changes(old_version, new_version, log):
    """Log the rows whose share changed between two BOM versions, and the rows only in the newer one."""
    old = read_bom_table(old_version)
    new = read_bom_table(new_version)
    for _, new_row in new.iterrows():
        same_product = old["product_ref"] == new_row["product_ref"]
        same_label = old["material_label_source"] == new_row["material_label_source"]
        match = old[same_product & same_label]
        if pd.isna(new_row["share_pct"]):
            continue
        if len(match) == 0:
            log.append(("bom", f"{old_version} -> {new_version} {new_row['product_ref']}: new row '{new_row['material_label_source']}' ({new_row['material_family']}), share {float(new_row['share_pct']):.1%}, mass {float(new_row['mass_kg']):.1f} kg."))
            continue
        old_share = float(match.iloc[0]["share_pct"])
        new_share = float(new_row["share_pct"])
        if abs(new_share - old_share) > 1e-9:
            log.append(("bom", f"{old_version} -> {new_version} {new_row['product_ref']} / {new_row['material_label_source']}: share {old_share:.1%} -> {new_share:.1%}, mass {match.iloc[0]['mass_kg']} -> {new_row['mass_kg']} kg."))


def compare_bom_versions(log):
    """Log the differences between the three BOM versions and the data-quality assumptions."""
    log_version_changes("csv", "xlsx", log)
    log_version_changes("xlsx", "xlsx_20nov", log)
    log.append(("bom", "Reference = the latest BOM (20 Nov, `RM_Prices_XHEC_Challenge_v1.xlsx`)."))
    log.append(("bom", "Mass discrepancies between the BOM versions and the product datasheet are documented rather than resolved. The new RM AirSeT masses are derived (share x total mass), not measured."))
    log.append(("bom", f"Price proxies for the new rows: epoxy = client epoxy price (linked to S11 before 2018); brass = {config.BRASS_COPPER_SHARE:.0%} copper + {1 - config.BRASS_COPPER_SHARE:.0%} zinc; PE / PVC / PP = assumed {config.PLASTIC_LEVEL_2021_EUR_T['COMMODITY']:.0f} EUR/t in 2021 x S11. Unpriced mass ('Other' and unidentified remainders) is held flat."))
    log.append(("bom", "Older versions (18 Nov, 12 Nov): the row 'Carbon steel (to confirm)' is priced as carbon steel, at the share taken from its label in the 12 Nov csv."))
