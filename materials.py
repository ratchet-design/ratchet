"""Sourced material library. Units: mm, N, MPa, tonne/mm3 (steel 7.85e-9).
Metals and moulded plastics: typical or minimum datasheet values. Printed (FDM) values vary a lot with printer, nozzle, speed,
temperature, infill and moisture: they are the maker's test coupons, not a guarantee for your part. Printed entries give the in-plane
(XY) E, yield and Sut, and z_strength_MPa = the tensile stress at break of an upright (Z) coupon, the layer-bond strength fdm.py checks.
Plastics yield = Sut when the sheet gives only the peak stress. `verified` False = at least one number is not confirmed in the cited
source; `assumed` names it (a typical value, not a measured one). A user's own numbers always win in fill().
Extra fields (conductivity_W_mK, expansion_per_K, specific_heat_J_kgK, damping_ratio, plastic_curve, by_temperature) are there only where
a source gives them; `sources` says where each came from. Their formats are CONTRACT.md's. Rubbers and orthotropic materials are in RUBBERS
and ORTHOTROPIC: they have no single E and nu, so they are not in MATERIALS and resolve() does not name them; fill() does.
The user's own entries (mymaterials.py) are read beside the library: resolve, get, echo, fill and table know them.
Usage: fill(material) takes a dict or a name; table() is the plain-text list for an AI client."""
import copy, math, re

import mymaterials

_A, _M = "https://www.azom.com/article.aspx?ArticleID=", "UltiMaker TDS, https://um-support-files.ultimaker.com/materials/2.85mm/tds/"


def _m(name, E, nu, y, sut, rho, src, z=None, assumed=(), aliases=()):
    d = {"name": name, "E_MPa": E, "nu": nu, "yield_MPa": y, "Sut_MPa": sut, "density_t_mm3": rho, "source": src, "verified": not assumed}
    if z is not None: d["z_strength_MPa"] = z
    if assumed: d["assumed"] = list(assumed)
    if aliases: d["aliases"] = list(aliases)  # generic names that resolve to this entry (matched like the key: case and spaces ignored)
    return d


_ENS, _PL = "https://www.ensingerplastics.com/", "https://plastore.it/cgi2018/file818/"
_OV = "https://steelnavigator.ovako.com/steel-grades/"
_TK = "https://ucpcdn.thyssenkrupp.com/_legacy/UCPthyssenkruppBAMXFrance/assets.files/product_pdf/carbon_flat_steel_/plates_and_slabs_carbon_steel/s235jr_1_0038_11_2016_engl.pdf"
_SWS, _SWQ = ("https://swisssteel-group.com/content-media/documents/Data-Sheets/" + x for x in ("Stainless-Steel/1.4404_en.pdf", "Engineering-Steel/42CrMoS4_en.pdf"))
_ADD, _MUR = "https://addupsolutions.com/wp-content/uploads/2023/10/AlSi10Mg-Material-Data-Sheet.pdf", "https://web01.murtfeldt.de/typo/fileadmin/user_upload/Downloads/3D-Druck/MURTFELDT_Technical_data_PA_2200_en.pdf"
MATERIALS = {k: _m(k, *v) for k, v in {
    "6061-T6": (68900, 0.33, 276, 310, 2.70e-9, _A + "6636 (AZoM, Aluminium 6061)", None, (), ["Aluminum 6061-T6", "3.3211"]),
    "6082-T6": (70000, 0.33, 250, 290, 2.70e-9, _A + "2813 (AZoM, Aluminium 6082, EN 755-2 T6: the lowest minimum of bar to 150 mm and tube)", None, ("nu (as 6061)",), ["Aluminum 6082-T6", "EN AW-6082", "3.2315", "AlSi1MgMn"]),
    "6063-T6": (69500, 0.33, 170, 215, 2.70e-9, _A + "2812 (AZoM, Aluminium 6063, EN 755-2 T6 minimums: bar to 150 mm, tube to 25 mm, profiles to 10 mm wall; 160 and 195 above)", None, ("nu (as 6061)",), ["Aluminum 6063-T6", "EN AW-6063", "3.3206", "AlMg0.7Si"]),
    "7075-T6": (71700, 0.33, 503, 572, 2.81e-9, "MatWeb 7075-T6 datasheet (AA typical, 1.6 mm), https://www.anchorharvey.com/wp-content/uploads/2026/04/anchorharvey-aluminum7075-datasheet.pdf", None, (), ["Aluminum 7075-T6", "3.4365"]),
    "5052-H32": (70300, 0.33, 193, 228, 2.68e-9, "E: https://americansteelandaluminum.com/resources/materials/5052-aluminum/ ; yield, Sut (228-262): https://www.rapid-protos.com/5052-aluminum-sheet-5052-h32/ ; nu, density: " + _A + "6626"),
    "A36": (200000, 0.26, 250, 400, 7.85e-9, _A + "6117 (AZoM, ASTM A36; Sut is the 400-550 minimum)", None, (), ["steel", "Structural Steel (A36)"]),
    "S235JR": (210000, 0.3, 235, 360, 7.85e-9, _TK + " (EN 10025-2 minimums to 16 mm; yield 225 above 16 to 40 mm); nu: " + _OV + "s235/pdf", None, (), ["Steel S235JR (1.0038)", "S235", "1.0038", "St37-2"]),
    "S355J2": (210000, 0.3, 355, 490, 7.80e-9, _OV + "s355j2/pdf (minimums to 16 mm; yield 345 to 40 mm, 335 to 63 mm, 325 to 80 mm)", None, (), ["Steel S355J2 (1.0577)", "S355", "1.0577", "St52-3"]),
    "C45": (210000, 0.3, 300, 590, 7.80e-9, _OV + "c45/pdf (normalized bar 10 to 50 mm: yield minimum; Sut is the lowest of the hot rolled range 590-740)", None, (), ["Steel C45 (1.0503, 1045)", "1.0503", "1.1191", "1045", "AISI 1045", "C45E", "Ck45"]),
    "42CrMo4": (210000, 0.3, 650, 900, 7.72e-9, _SWQ + " (+QT minimums for 40 to 80 mm; yield 750 for 16 to 40 mm); nu: as S355, " + _OV + "s355j2/pdf", None, ("nu (as S355)",), ["Steel 42CrMo4 +QT (1.7225, 4140)", "1.7225", "4140", "AISI 4140"]),
    "1018": (205000, 0.29, 370, 440, 7.87e-9, _A + "6115 and 9138 (AZoM, AISI 1018 cold drawn)"),
    "4130": (205000, 0.29, 435, 670, 7.85e-9, "4130 normalized at 870 C, https://quickparts.com/wp-content/uploads/2024/05/Steel-4130.pdf", None, (), ["Steel 4130 (normalized)"]),
    "304": (193000, 0.29, 205, 515, 8.00e-9, _A + "965 (AZoM, grade 304 annealed; yield and Sut are the spec minimums); nu: https://kmac-distribution.com/technical/304-stainless.htm", None, (), ["Stainless Steel 304", "1.4301", "AISI 304", "SS304", "X5CrNi18-10"]),
    "316L": (200000, 0.29, 200, 500, 8.00e-9, _SWS + " (1.4404 bar to 160 mm, minimums)", None, ("nu (as 304)",), ["Stainless Steel 316L (1.4404)", "1.4404", "AISI 316L", "SS316L", "X2CrNiMo17-12-2"]),
    "Ti-6Al-4V": (114000, 0.34, 910, 1000, 4.42e-9, _A + "1547 (AZoM, U.S. Titanium Ti6Al4V Grade 5, typical); nu 0.31-0.342: https://www.timet.com/documents/datasheets/alpha-and-beta-alloys/timetal-6-4.pdf and https://www.aerospacemetals.com/wp-content/uploads/2023/07/Titanium-Ti-6Al-4V-Grade-5-ELI-Annealed-Data-Sheet-.pdf", None, (), ["Titanium Ti-6Al-4V", "3.7165", "TiAl6V4", "Ti64", "Ti 6-4", "Titanium Grade 5"]),
    "brass-360": (117000, 0.34, 124, 338, 8.49e-9, _A + "6391 (AZoM, UNS C36000 free-cutting brass; yield and Sut are the lowest of the temper range)"),
    "AlSi10Mg": (71000, 0.33, 230, 363, 2.67e-9, _ADD + " (metal printed, stress relieved: the lower of flat and upright)", None, ("nu (as 6061)",), ["Aluminum AlSi10Mg (metal print, stress relieved)", "AlSi10Mg print"]),
    "ABS": (2760, 0.39, 48, 48, 1.05e-9, "SABIC Cycolac MG37EPX datasheet rev 2019 (ISO 527, 5 mm/min), https://plastore.it/cgi2018/file818/1193_abs%20cycolac%20mg37ep.pdf ; nu (ABS, room temperature, Bayer Part and Mold Design guide table 3-1): https://kompozit.org.tr/wp-content/uploads/2021/11/A_Design_Guide_Part_and_Mold_Design_Engi.pdf"),
    "PC": (2350, 0.38, 62, 62, 1.20e-9, "SABIC Lexan 141R datasheet (E ISO 527, yield ASTM D638), https://www.sabic.com/en/products/documents/lexan-resin_141r_americas_technical_data_sheet/en ; nu (Makrolon PC sheet, ASTM E132): https://www.professionalplastics.com/professionalplastics/content/downloads/Makrolon_OP-V_data.pdf"),
    "nylon66": (3100, 0.37, 82, 82, 1.14e-9, "DuPont Zytel 101L NC010, dry as moulded (conditioned: E 1400, yield 55), https://plastore.it/cgi2018/file818/2091_pa%2066%20zytel%20101L.pdf"),
    "PEEK": (4200, 0.38, 116, 116, 1.31e-9, _ENS + "en/shapes/products/peek-tecapeek-natural (machined stock, ISO 527)", None, ("nu (as PC)",), ["PEEK plastic"]),
    "acetal": (3100, 0.37, 71, 71, 1.42e-9, "DuPont Delrin 500P NC010 (ISO 527), https://www.picoplast.nl/uploads/Delrin%20500P%20NC010%20-%20MDS%20-%20EN.pdf"),
    "HDPE": (1000, 0.45, 25, 25, 0.947e-9, "Direct Plastics HDPE data sheet (injection moulded), https://www.directplastics.co.uk/pub/pdf/datasheets/HDPE%20Data%20Sheet.pdf ; nu: https://protoxyz.com/materials/plastic/HDPE ; Sut = yield, the largest tensile stress of injection moulded HDPE (MOL TIPELIN 1108J, ISO 527, room temperature: yield 28, break 13): https://mol.hu/images/mol_hu/pdf/polymers/products/hdpe-medium-and-high-density-polyethylene/tipelin_1108j_eng_2018.pdf"),
    "acrylic": (3103, 0.35, 70, 70, 1.19e-9, "Plexiglas V825 PMMA (E 450 ksi, strength 10200 psi, ASTM D638), https://hongrunplastics.com/public/uploads/images/20251010/V825.pdf ; nu (Plexiglas G sheet): https://www.alro.com/dataPDF/Plastics/PlasticsBrochures/Brochure_PlexiglasG.pdf"),
    "PLA-print": (3250, 0.33, 52.5, 52.5, 1.24e-9, "UltiMaker PLA TDS (XY flat; Z up break 33.1), https://pdf.directindustry.com/pdf/ultimaker/pla/196653-744526.html ; nu (strain gauges, 0.329 and 0.327): http://experimentalni-mechanika.cz/cs/konference/konference/2020.html?download=2844:tensile-tests-of-3d-printed-pla-and-calibration-of-an-orthotropic-material-model", 33.1),
    "PETG-print": (1939, 0.37, 46.2, 46.2, 1.27e-9, _M + "PETG/Ultimaker-PETG-TDS-v1.00.pdf (XY flat; Z up break 19.0) ; nu (image correlation, cubic infill, room temperature): https://pmc.ncbi.nlm.nih.gov/articles/PMC11901100/", 19.0, ["nu (measured on a partly filled PETG print; 0.32 to 0.46 by infill pattern)"]),
    "ABS-print": (1962, 0.38, 38.1, 38.1, 1.10e-9, _M + "ABS/Ultimaker-ABS-TDS-v5.00.pdf (XY flat; Z up break 19.0) ; nu (solid FFF ABS, strain gauges, ASTM E132): https://pmc.ncbi.nlm.nih.gov/articles/PMC11511427/", 19.0),
    "ASA-print": (1600, 0.35, 42, 42, 1.07e-9, "Prusament ASA TDS 2024 (horizontal; z = interlayer adhesion 11 MPa), https://storage.googleapis.com/prusa3d-content-prod-14e8-wordpress-prusament-prod/2024/05/39e4d757-tds_prusament-asa_2024_cs.pdf", 11, ["nu"]),
    "PA12-print": (1510, 0.35, 49.3, 49.3, 1.01e-9, "Stratasys FDM Nylon 12 data sheet (on edge XZ; upright ZX yield 41.8; sheet density 1.01), https://prod-cms.stratasys.com/siteassets/materials/materials-catalog/fdm-materials/nylon-12/mds_fdm_nylon-12_0921a.pdf", 41.8, ["nu"]),
    "PA12-SLS-print": (1650, 0.35, 48, 48, 0.93e-9, _MUR + " (EOS PA 2200, laser sintered; upright 42)", 42, ("nu",)),
    "PA-CF-print": (3886, 0.32, 52.4, 52.4, 1.03e-9, "UltiMaker Nylon CF TDS (non-annealed, XY flat; Z up break 40.9), https://ultimaker.com/wp-content/uploads/2025/03/Nylon_CF_Slide-TDS-English-v1.00.pdf ; nu (flat, annealed, image correlation): https://www.mdpi.com/2227-7080/13/10/456", 40.9, ["nu (measured on MakerBot Nylon 12 CF, not this filament)"]),
}.items()}

# brittle: no yield strength; strength.py judges the largest tension against Sut_MPa and the largest compression against Suc_MPa
_GJL, _GJL2 = "https://www.kippwerk.de/en/en-gjl-250", "https://www.mfgrobots.com/Article/material/metal/39356.html"
_A48 = "https://www.pentictonfoundry.com/news/gray-iron-astm-a48-class-40/"
for _k, _v, _c in (("EN-GJL-250", (110000, 0.25, None, 250, 7.20e-9, _GJL + " (E 103 to 118 GPa, Sut 250 to 350 is the range: the lowest is used, compressive strength 840) ; nu 0.24 to 0.26: " + _GJL2, None, (), ["Gray cast iron EN-GJL-250 (GG25)", "GG25", "cast iron", "gray iron"]), 840),
                   ("A48-40", (110000, 0.25, None, 276, 7.15e-9, _A48 + " (Sut 40 ksi, compressive strength 150 ksi) ; E and nu: EN-GJL-250, " + _GJL, None, ("E", "nu"), ["Gray cast iron ASTM A48 Class 40", "Class 40 gray iron"]), 1034)):
    MATERIALS[_k] = {**_m(_k, *_v), "brittle": True, "Suc_MPa": _c}; del MATERIALS[_k]["yield_MPa"]

# full names for the entries above that list none, so a picker shows one naming style (a name is also accepted by resolve)
for _k, _n in {"5052-H32": "Aluminum 5052-H32", "1018": "Steel 1018 (cold drawn)", "brass-360": "Brass 360 (free-cutting)", "ABS": "ABS plastic (molded)", "PC": "Polycarbonate (PC)",
               "nylon66": "Nylon 66 (PA66)", "acetal": "Acetal (Delrin POM)", "HDPE": "HDPE plastic", "acrylic": "Acrylic (PMMA)", "PLA-print": "PLA (3D printed)",
               "PETG-print": "PETG (3D printed)", "ABS-print": "ABS (3D printed)", "ASA-print": "ASA (3D printed)", "PA12-print": "Nylon PA12 (3D printed)", "PA12-SLS-print": "Nylon PA12 (laser sintered, SLS)", "PA-CF-print": "Carbon-fiber nylon (3D printed)"}.items():
    MATERIALS[_k].setdefault("aliases", []).append(_n)

# thermal, damping, plasticity and hot values. A field a source does not give is left out.
_EC3 = "EN 1993-1-2, https://www.phd.eng.br/wp-content/uploads/2015/12/en.1993.1.2.2005.pdf"
_EC9 = "EN 1999-1-2, https://www.phd.eng.br/wp-content/uploads/2014/11/en.1999.1.2.2007.pdf"
_TIMET = "https://www.timet.com/documents/datasheets/alpha-and-beta-alloys/timetal-6-4.pdf"
_QP = "https://quickparts.com/wp-content/uploads/2024/05/Steel-4130.pdf"
_DP = "https://www.directplastics.co.uk/pub/pdf/datasheets/HDPE%20Data%20Sheet.pdf"
_TAP = "https://www.tapplastics.com/image/pdf/GP%20Physical%20Properties.pdf"
_TH = ("conductivity_W_mK", "expansion_per_K", "specific_heat_J_kgK")
_THERMAL = {  # key: (value, source) for each of _TH, None = no source. expansion_per_K is the mean from about 20 C
    "EN-GJL-250": (None, (10.5e-6, _GJL2), None),
    "A48-40": ((46, _A48), (11e-6, _A48), (490, _A48)),
    "6061-T6": ((167, _A + "6636"), (23.2e-6, _A + "6636"), (911, _EC9)),
    "7075-T6": tuple((v, "https://www.anchorharvey.com/wp-content/uploads/2026/04/anchorharvey-aluminum7075-datasheet.pdf") for v in (130, 23.6e-6, 960)),
    "5052-H32": ((137, _A + "6626 (H38)"), (23.8e-6, _A + "6626"), (911, _EC9)),
    "A36": ((53.3, _EC3), (12.5e-6, _EC3), (440, _EC3)),
    "1018": ((51.9, _A + "9138"), (12.5e-6, _EC3), (440, _EC3)),
    "4130": ((42.7, _QP), (12.5e-6, _EC3 + " (carbon steel)"), (477, _QP)),
    "304": ((14.9, _EC3), (17.2e-6, _A + "965"), (500, _A + "965")),
    "6082-T6": ((180, _A + "2813"), (24e-6, _A + "2813"), (911, _EC9)),
    "6063-T6": ((200, _A + "2812"), (23.5e-6, _A + "2812"), (911, _EC9)),
    "C45": ((42.5, _OV + "c45/pdf (mid of 40-45)"), (12e-6, _OV + "c45/pdf"), (470, _OV + "c45/pdf (mid of 460-480)")),
    "PEEK": ((0.27, _ENS + "en/shapes/products/peek-tecapeek-natural"), (50e-6, _ENS + "en/shapes/products/peek-tecapeek-natural"), (1100, _ENS + "en/shapes/products/peek-tecapeek-natural")),
    "S235JR": ((54, _TK), (11.1e-6, _TK), (461, _TK)),
    "S355J2": ((42.5, _OV + "s355j2/pdf (mid of 40-45)"), (12e-6, _OV + "s355j2/pdf"), (470, _OV + "s355j2/pdf (mid of 460-480)")),
    "42CrMo4": ((42.6, _SWQ), (12.5e-6, _EC3 + " (carbon steel)"), (470, _SWQ)),
    "316L": ((15, _SWS), (16e-6, _SWS), (500, _SWS)),
    "AlSi10Mg": ((120, _ADD + " (lowest of 120-160)"), (21e-6, _ADD), (911, _EC9)),
    "Ti-6Al-4V": ((6.6, _TIMET), (9.0e-6, _TIMET), (580, _TIMET)),
    "brass-360": ((115, _A + "6391"), (20.5e-6, _A + "6391"), (377, "https://alloys.copper.org/alloy/C36000")),
    "ABS": (None, (60e-6, _PL + "1193_abs%20cycolac%20mg37ep.pdf"), None),
    "PC": ((0.20, _PL + "5982_pc_makrolon_2405.pdf"), (65e-6, _PL + "5982_pc_makrolon_2405.pdf"), (1300, _ENS + "en-gb/shapes/tecanat-natural")),
    "nylon66": ((0.36, _ENS + "en-us/shapes/pa66-tecamid-66-natural"), (100e-6, _PL + "2091_pa%2066%20zytel%20101L.pdf"), (1500, _ENS + "en-us/shapes/pa66-tecamid-66-natural")),
    "acetal": ((0.39, _ENS + "en-gb/shapes/acetal-tecaform-ah-natural (POM-C)"), (100e-6, "https://www.picoplast.nl/uploads/Delrin%20500P%20NC010%20-%20MDS%20-%20EN.pdf"), (1400, _ENS + "en-gb/shapes/acetal-tecaform-ah-natural (POM-C)")),
    "HDPE": ((0.39, _DP + " (mid of 0.35-0.43)"), (140e-6, _DP + " (mid of 130-150e-6)"), (1850, _DP + " (mid of 1700-2000)")),
    "acrylic": ((0.19, _TAP), (72e-6, _TAP), (1470, _TAP)),
}
_IRV = "Tom Irvine, Damping Properties of Materials, https://www.vibrationdata.com/tutorials_alt/damping.pdf"
_STEEL = (0.0015, "typical: mid of the bare steel structure range 0.001-0.002, " + _IRV)
_METAL = (0.002, "typical, assumed: the source gives only < 0.01 for metals in the elastic range; a low value errs toward a higher response. " + _IRV)
_DAMPING = {**dict.fromkeys(("A36", "1018", "4130", "304", "S235JR", "S355J2", "C45", "42CrMo4", "316L"), _STEEL), **dict.fromkeys(("6061-T6", "7075-T6", "5052-H32", "Ti-6Al-4V", "brass-360", "6082-T6", "6063-T6", "AlSi10Mg"), _METAL),
            "acrylic": (0.015, "typical: half the Plexiglas loss factor 0.02-0.04, " + _IRV),
            "ABS-print": (0.0058, "half the loss factor 0.0116 of solid FDM ABS (DMA, 1 Hz, room temperature); the same beams gave 0.016 in free vibration, and the lower value errs toward a higher response. He et al. 2023, https://pmc.ncbi.nlm.nih.gov/articles/PMC9863848/")}
_ELONG = {  # ductile metals: elongation at break, for the plastic curve
    "6061-T6": (0.12, _A + "6636"), "7075-T6": (0.11, "https://www.anchorharvey.com/wp-content/uploads/2026/04/anchorharvey-aluminum7075-datasheet.pdf"),
    "5052-H32": (0.12, "https://www.rapid-protos.com/5052-aluminum-sheet-5052-h32/"), "A36": (0.20, _A + "6117"), "1018": (0.15, _A + "6115"),
    "4130": (0.255, _QP), "304": (0.40, _A + "965"), "Ti-6Al-4V": (0.10, _A + "1547"), "brass-360": (0.53, _A + "6391"),
    "6082-T6": (0.08, _A + "2813"), "6063-T6": (0.08, _A + "2812"), "C45": (0.14, _OV + "c45/pdf"), "S235JR": (0.26, _OV + "s235/pdf"), "S355J2": (0.22, _OV + "s355j2/pdf"), "42CrMo4": (0.11, _SWQ), "316L": (0.40, _SWS), "AlSi10Mg": (0.04, _ADD)}


def _interp(x, pts):
    """Linear between the (x, y) points, constant outside."""
    if x <= pts[0][0]: return pts[0][1]
    for (a, ya), (b, yb) in zip(pts, pts[1:]):
        if x <= b: return ya + (yb - ya) * (x - a) / (b - a)
    return pts[-1][1]


def _hot_tables():
    """key -> (temperatures C, {field: factor on the room value}, {temperature: mean expansion from 20 C}, source)."""
    cs, ss, al, ti = (20, 100, 200, 300, 400, 500, 600), (20, 100, 200, 300, 400, 500), (20, 100, 150, 200, 250, 300, 350), (20, 315, 425, 650)
    f = lambda T, fn: [fn(t) / fn(T[0]) for t in T]
    carbon = (cs, {"E_MPa": [1, 1, .9, .8, .7, .6, .31], "yield_MPa": [1, 1, .89, .78, .65, .53, .30],
                   "conductivity_W_mK": f(cs, lambda t: 54 - .0333 * t), "specific_heat_J_kgK": f(cs, lambda t: 425 + .773 * t - 1.69e-3 * t * t + 2.22e-6 * t ** 3)},
              {t: (1.2e-5 * t + .4e-8 * t * t - 2.416e-4) / (t - 20) for t in cs[1:]}, _EC3 + " (carbon steel; yield = 0.2% proof, Annex E)")
    stainless = (ss, {"E_MPa": [1, .96, .92, .88, .84, .80], "yield_MPa": [1, .82, .68, .64, .60, .54], "conductivity_W_mK": f(ss, lambda t: 14.6 + .0127 * t), "specific_heat_J_kgK": [1] * 6},
                 {t: _interp(t, [(100, 17.2e-6), (315, 17.8e-6), (538, 18.4e-6)]) for t in ss[1:]}, _EC3 + " (1.4301; yield = 0.2% proof); expansion and specific heat: " + _A + "965")
    alu = lambda ky: (al, {"E_MPa": [v / 70000 for v in (70000, 67900, 65100, 60200, 54600, 47600, 37800)], **({"yield_MPa": ky} if ky else {}), "specific_heat_J_kgK": f(al, lambda t: .41 * t + 903)},
                      {t: 22.5e-6 + 1e-8 * (t + 20) for t in al[1:]}, _EC9 + (" (yield = 0.2% proof)" if ky else " (no yield table for this alloy: yield stays at its room value)"))
    titanium = (ti, {"conductivity_W_mK": f(ti, lambda t: _interp(t, [(20, 6.6), (315, 10.6), (650, 17.5)])), "specific_heat_J_kgK": f(ti, lambda t: _interp(t, [(20, 580), (425, 670), (870, 930)]))},
                {t: _interp(t, [(100, 9.0e-6), (425, 9.4e-6), (650, 9.7e-6)]) for t in ti[1:]}, _TIMET + " (interpolated between its temperatures; no E or yield against temperature)")
    return {**dict.fromkeys(("A36", "1018", "4130", "S235JR", "S355J2", "C45", "42CrMo4"), carbon), "304": stainless, "6061-T6": alu([1, .95, .91, .79, .55, .31, .10]),
            "5052-H32": alu([1, 1, .92, .52, .29, .20, .12]), "7075-T6": alu(None), "Ti-6Al-4V": titanium}


_HOT = _hot_tables()


def _rows(key, values, skip=()):
    """The by_temperature rows of a library entry on these room values; the fields in skip stay single values."""
    T, factor, expansion, _ = _HOT[key]
    rows = []
    for i, t in enumerate(T):
        r = {"T_C": t, **{f: float(f"{values[f] * k[i]:.5g}") for f, k in factor.items() if f not in skip and f in values}}
        if "expansion_per_K" not in skip: r["expansion_per_K"] = float(f"{expansion.get(t, values['expansion_per_K']):.4g}")
        rows.append(r)
    return rows


def _curve(E, y, sut, elong):
    """[[true stress MPa, plastic strain], ...] from yield to the true tensile strength, Ramberg-Osgood shaped. Assumed shape: the
    engineering uniform strain is min(1 - yield/Sut, elongation at break). Flat (perfectly plastic) after the last row."""
    eu = min(1 - y / sut, elong)
    st, end = sut * (1 + eu), math.log(1 + eu) - sut * (1 + eu) / E  # true stress and plastic strain at the tensile strength
    if st <= 1.001 * y or end <= 0.004: return [[y, 0]]
    n = math.log((end + 0.002) / 0.002) / math.log(st / y)
    ep = [0] + [p for p in (0.002, 0.005, 0.01, 0.02, 0.05, 0.1, 0.15, 0.2, 0.3) if p < 0.9 * end] + [round(end, 4)]
    return [[round(y * ((p + 0.002) / 0.002) ** (1 / n), 1), p] for p in ep]


for _k, _v in MATERIALS.items():
    _s = _v["sources"] = {}
    for _f, _x in zip(_TH, _THERMAL.get(_k, ())):
        if _x: _v[_f], _s[_f] = _x
    if _k in _DAMPING: _v["damping_ratio"], _s["damping_ratio"] = _DAMPING[_k]
    if _k in _ELONG:
        _v["plastic_curve"] = _curve(_v["E_MPa"], _v["yield_MPa"], _v["Sut_MPa"], _ELONG[_k][0])
        _s["plastic_curve"] = "built from this entry's E, yield and Sut and the elongation (Ramberg-Osgood shape, not a measured curve); elongation: " + _ELONG[_k][1]
    if _k in _HOT: _v["by_temperature"], _s["by_temperature"] = _rows(_k, _v), _HOT[_k][3]

# rubbers: hyperelastic constants from published fits, strain_range = engineering strain the fit covers (uniaxial tension).
_UCL = "UCL soft-robotics material database (Neo-Hookean fit to uniaxial tests up to rupture; the paper says one term fits poorly), https://discovery.ucl.ac.uk/10112846/1/Towards_a_Common_Framework_and_Database_of_Materials_for_Soft_Robotics___Revision2.pdf"
_SO = "https://www.smooth-on.com/tb/files/"
RUBBERS = {k: {"name": k, **v} for k, v in {
    "natural-rubber": {"density_t_mm3": 0.91e-9, "hyperelastic": {"model": "mooney_rivlin", "constants": {"C10_MPa": 0.0869, "C01_MPa": 0.1326}}, "strain_range": [0.02, 1.18],
        "verified": False, "assumed": ["density (raw polymer; compounds are denser)", "unit of the paper's constants read as kg/cm2"], "aliases": ["Natural rubber (Treloar)"],
        "source": "Mooney-Rivlin fit to Treloar's data, https://arxiv.org/pdf/1608.05801v1 (labelled N/mm2, but its stresses are Treloar's kg/cm2: C1/2, C2/2 x 0.0980665); density: https://vulcanmx.com/resources/materials/nr-sbr-br"},
    "silicone-30A": {"density_t_mm3": 1.08e-9, "hyperelastic": {"model": "neo_hookean", "constants": {"C10_MPa": 0.24203}}, "strain_range": [0, 3.64],
        "verified": True, "aliases": ["Silicone 30A (Dragon Skin 30)"], "source": _UCL + " ; density, elongation: " + _SO + "DRAGON_SKIN_SERIES_TB.pdf"},
    "silicone-00-30": {"density_t_mm3": 1.07e-9, "hyperelastic": {"model": "neo_hookean", "constants": {"C10_MPa": 0.03245}}, "strain_range": [0, 9.0],
        "verified": True, "aliases": ["Silicone 00-30 (Ecoflex 00-30)"], "source": _UCL + " ; density, elongation: " + _SO + "ECOFLEX_SERIES_TB.pdf"},
    "filled-rubber-NR-SBR": {"density_t_mm3": 1.1e-9, "hyperelastic": {"model": "yeoh", "constants": {"C10_MPa": 1.61168, "C20_MPa": 0.46206, "C30_MPa": 0.45899}}, "strain_range": [-0.45, 0],
        "verified": False, "assumed": ["density (typical filled compound)", "behaviour in tension and shear (the fit is from compression only)"], "aliases": ["Filled rubber (NR/SBR bumper compound)"],
        "source": "one filled natural / styrene-butadiene rubber bumper compound, Yeoh fit to uniaxial compression to 45% at 25 C, Huri 2024, https://pmc.ncbi.nlm.nih.gov/articles/PMC11398033/"},
}.items()}
for _v in RUBBERS.values():
    _v["damping_ratio"], _v["sources"] = 0.05, {"damping_ratio": "typical rubber, " + _IRV}

# orthotropic: E_MPa [E1, E2, E3], nu [nu12, nu13, nu23], G_MPa [G12, G13, G23]; 1 = fibre or print x, 3 = through the layers
ORTHOTROPIC = {k: {"name": k, **v} for k, v in {
    "carbon-epoxy-AS4-8552": {"density_t_mm3": 1.58e-9, "orthotropic": {"E_MPa": [127278, 9239, 9239], "nu": [0.302, 0.302, 0.49], "G_MPa": [4826, 4826, 3190]},
        "strength_MPa": {"1_tension": 1995.8, "1_compression": 1397.6, "2_tension": 63.9, "2_compression": 267.9, "12_shear": 91.6, "3_tension": 63.9, "3_compression": 267.9, "13_shear": 91.6, "23_shear": 63.9},
        "damping_ratio": 0.0025, "sources": {"damping_ratio": "typical: bare composite structure 0.002-0.003, " + _IRV},
        "verified": True, "aliases": ["Carbon/epoxy UD ply (AS4/8552)"],
        "source": "one unidirectional ply, room temperature dry means: NCAMP CAM-RP-2010-002, https://www.wichita.edu/industry_and_defense/NIAR/Research/hexcel-8552/AS4-Unitape-2.pdf ; density: https://www.hexcel.com/wp-content/uploads/2025/12/HexPly_8552_eu_DataSheet1.pdf ; E3 = E2, nu13 = nu12, G13 = G12, nu23 0.49, G23 3190: measured AS4/8552 UD coupons, table 5 of https://pmc.ncbi.nlm.nih.gov/articles/PMC11477716/ ; strengths: the same NCAMP report, 12_shear is the stress at 5 % shear; direction 3 is taken like 2 and 13_shear like 12_shear, as with the stiffness, and 23_shear = 2_tension (a shear across the fibres pulls with the same stress at 45 degrees): assumed, a sheet does not use them"},
    "PLA-print-ortho": {"density_t_mm3": 1.24e-9, "orthotropic": {"E_MPa": [2669, 2583, 2208], "nu": [0.43, 0.447, 0.37], "G_MPa": [919, 844, 844]},
        "verified": True, "aliases": ["PLA printed, along and across layers"],
        "source": "one printed PLA, Schurger 2026 (from the author's thesis): nu_xy 0.43, nu_yz = nu_zx 0.37, so nu13 = 0.37 E1/E3, https://pdfs.semanticscholar.org/a0c4/5f877f0e662dda424e99d6735888edef5c2e.pdf ; density: PLA-print"},
}.items()}
_SPECIAL = {**RUBBERS, **ORTHOTROPIC}

_F = ("E_MPa", "nu", "yield_MPa", "density_t_mm3", "Sut_MPa", "Suc_MPa", "brittle", "z_strength_MPa", *_TH, "damping_ratio")  # copied into the setup; name, source, verified stay in the library
_FS = ("density_t_mm3", "damping_ratio", "hyperelastic", "orthotropic", "strength_MPa")  # the same for RUBBERS and ORTHOTROPIC
_key = lambda s: re.sub(r"[^a-z0-9]", "", str(s).lower())
_KEYS = {_key(n): k for k, v in MATERIALS.items() for n in (k, *v.get("aliases", ()))}  # a key or an alias listed in its entry
_SKEYS = {_key(n): k for k, v in _SPECIAL.items() for n in (k, *v.get("aliases", ()))}


def library_name(name):
    """The library entry (rubbers and orthotropic ones too) a name or alias stands for, else None."""
    return _KEYS.get(_key(name)) or _SKEYS.get(_key(name)) if isinstance(name, str) else None


def resolve(name):
    """The library key, or the name of the user's own material, that a material name (or an alias such as "steel") stands for, else None."""
    return (_KEYS.get(_key(name)) or (None if _key(name) in _SKEYS else mymaterials.find(name))) if isinstance(name, str) else None


def get(key):
    """The entry of a key resolve() gave."""
    return MATERIALS.get(key) or mymaterials.load().get(key)


def echo(name):
    """The line that shows what a name resolved to, e.g. "steel -> A36"; None when the name is unknown or already the key."""
    k = resolve(name)
    if k and k not in MATERIALS: return f"{name} -> your own material: {mymaterials.text(get(k))}"
    return f"{name} -> {k}" if k and name != k else None


def shipped(name):
    """The entry of the shipped library under this name or alias, None when it has none (a saved material of the user is not one)."""
    k = _key(name or ""); return MATERIALS.get(_KEYS.get(k)) or _SPECIAL.get(_SKEYS.get(k))


FAMILIES = {("alumin", "alu", "al"): ("6061-T6", "6082-T6", "6063-T6", "7075-T6", "5052-H32"), ("stainless", "inox"): ("304", "316L"), ("steel",): ("A36", "S235JR", "S355J2", "C45", "42CrMo4", "1018", "4130"),
            ("titan",): ("Ti-6Al-4V",), ("brass",): ("brass-360",), ("nylon", "pa6", "polyamide"): ("nylon66", "PA12-print", "PA12-SLS-print"), ("pla",): ("PLA-print",), ("petg",): ("PETG-print",), ("asa",): ("ASA-print",),
            ("polycarbonate",): ("PC",), ("pom", "delrin"): ("acetal",), ("pmma", "plexi"): ("acrylic",), ("plastic",): ("ABS", "PC", "nylon66", "acetal", "HDPE", "acrylic", "PEEK")}


def near(name):
    """The library keys an unknown name may mean: those with its grade number ("Al 6061"), else those of its family ("aluminium"), the first family that fits. Never taken by itself: grades of one family differ by a factor of three."""
    words = re.findall(r"[a-z0-9]+", str(name).lower())
    if g := [k for k in MATERIALS for w in words if len(w) > 2 and w[0].isdigit() and k.lower().startswith(w)]: return list(dict.fromkeys(g))
    return next((list(ks) for f, ks in FAMILIES.items() if any(w == x or len(x) > 4 and w.startswith(x) for w in words for x in f)), [])


def fill(material):
    """A name string or a dict -> a setup material dict. A dict whose name is a library key gets missing fields filled; its own numbers win."""
    m = {"name": material} if isinstance(material, str) else dict(material)
    k = _KEYS.get(_key(m.get("name", "")))
    if k is None:
        if s := _SKEYS.get(_key(m.get("name", ""))): return {**{f: copy.deepcopy(_SPECIAL[s][f]) for f in _FS if f in _SPECIAL[s]}, **m}
        if n := mymaterials.find(m.get("name")): return mymaterials.into(n, m)
        if m.get("name") is not None and not {"E_MPa", "hyperelastic", "orthotropic", "conductivity_W_mK"} & m.keys(): raise ValueError(f"unknown material {m['name']!r} and no E_MPa; " + ("the library has " + ", ".join(f"{k} (yield {MATERIALS[k]['yield_MPa']:g} MPa)" for k in ks) + (f"; the user's own: {', '.join(own)}" if (own := mymaterials.load()) else "") + "; ask the user which one it is, or give the material's own numbers" if (ks := near(m["name"])) else f"known: {', '.join((*MATERIALS, *_SPECIAL, *mymaterials.load()))}"))
        return m
    out = {**{f: MATERIALS[k][f] for f in _F if f in MATERIALS[k]}, **m}
    if "hyperelastic" in m or "orthotropic" in m or out.get("brittle") is True: return out  # the user's own material model: the curve and the hot rows are for the isotropic one
    if any(isinstance(v, bool) or not isinstance(v, (int, float)) or not v > 0 for v in (out.get(f) for f in ("E_MPa", "yield_MPa", "Sut_MPa"))): return out  # nothing can be derived from these numbers; the setup check says what is wrong with them
    if k in _ELONG and "plastic_curve" not in m and out["Sut_MPa"] >= out["yield_MPa"]: out["plastic_curve"] = _curve(out["E_MPa"], out["yield_MPa"], out["Sut_MPa"], _ELONG[k][0])
    if k in _HOT and "by_temperature" not in m: out["by_temperature"] = _rows(k, out, [f for f in _TH if f in m])  # a number the user gave holds at every temperature
    return out


def _line(k, v):
    """One table line: the numbers, whether verified, where they come from."""
    if "E_MPa" in v:
        nums = f"E {v['E_MPa']} MPa, nu {v['nu']}, " + (f"yield {v['yield_MPa']} MPa, " if v.get("yield_MPa") else "") + f"Sut {v.get('Sut_MPa', 'not given')} MPa" + (f", BRITTLE (judged by its largest tension and compression, not by yield), compressive strength {v.get('Suc_MPa') or 'not known'} MPa" if v.get("brittle") else "")
    elif "hyperelastic" in v:
        nums = f"rubber, {v['hyperelastic']['model']} {v['hyperelastic']['constants']}" + (f", strain {v['strain_range'][0]} to {v['strain_range'][1]}" if "strain_range" in v else "")
    else:
        nums = "orthotropic " + ", ".join(f"{a} {b}" for a, b in v["orthotropic"].items()) + (f", judged in each direction by strength_MPa {v['strength_MPa']}" if "strength_MPa" in v else ", no strengths known: a safety factor needs your own strength_MPa")
    extra = "".join(f", {f} {v[f]}" for f in (*_TH, "damping_ratio") if f in v) + "".join(f", has {f}" for f in ("plastic_curve", "by_temperature") if f in v)
    return (f"{k}: {nums}, density {v.get('density_t_mm3', 'not given')} t/mm3" + (f", Z (layer) strength {v['z_strength_MPa']} MPa" if "z_strength_MPa" in v else "") + extra
            + (f" | {mymaterials.text(v)}" if v.get("own") else f" | {'verified' if v['verified'] else 'NOT fully verified: assumed ' + ', '.join(v['assumed'])} | {v['source']}"))


def table():
    """The library as plain text, one line per material, then the user's own ones."""
    every = {**MATERIALS, **_SPECIAL}
    return "\n".join([_line(k, v) for k, v in every.items()] + [f"{a}: same as {k} (alias)" for k, v in every.items() for a in v.get("aliases", ())] + [_line(k, v) for k, v in mymaterials.load().items()])
