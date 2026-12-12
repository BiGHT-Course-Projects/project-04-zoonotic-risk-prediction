EUROPE_BOUNDS = (-25, 34, 40, 72)
EXCLUDED_COUNTRIES = ("CH", "UK", "XK")

GAUL_TO_NUTS3_2021 = {
    # Serbia
    "RSG125372": "RS222",  # Branicevski
    "RSG125373": "RS110",  # Grad Beograd
    "RSG125375": "RS123",  # Juzno-backi
    "RSG125376": "RS122",  # Juzno-banatski
    "RSG125377": "RS212",  # Kolubarski
    "RSG125381": "RS213",  # Macvanski
    "RSG125382": "RS214",  # Moravicki
    "RSG125383": "RS225",  # Nisavski
    "RSG125387": "RS227",  # Podunavski
    "RSG125388": "RS215",  # Pomoravski
    "RSG125390": "RS216",  # Rasinski
    "RSG125391": "RS217",  # Raski
    "RSG125392": "RS125",  # Severno-backi
    "RSG125393": "RS124",  # Severno-banatski
    "RSG125394": "RS126",  # Srednje-banatski
    "RSG125395": "RS127",  # Sremski
    "RSG125396": "RS218",  # Sumadijski
    "RSG125399": "RS121",  # Zapadno-backi
    # Albania: district → parent county
    "ALG1305": "AL031",  # Berat → Berat
    "ALG1310": "AL012",  # Durres → Durrës
    "ALG1311": "AL021",  # Elbasan → Elbasan
    "ALG1312": "AL032",  # Fier → Fier
    "ALG1316": "AL022",  # Kavaje → Tiranë
    "ALG1319": "AL012",  # Kruje → Durrës
    "ALG1320": "AL031",  # Kucove → Berat
    "ALG1322": "AL014",  # Kurbin → Lezhë
    "ALG1323": "AL014",  # Lezhe → Lezhë
    "ALG1325": "AL032",  # Lushnje → Fier
    "ALG1327": "AL032",  # Mallakaster → Fier
    "ALG1332": "AL034",  # Pogradec → Korçë
    "ALG1338": "AL022",  # Tirane → Tiranë
    "ALG1340": "AL035",  # Vlore → Vlorë
    # Montenegro: one level-3 statistical region
    "MEG125351": "ME000",
    "MEG125355": "ME000",
    "MEG125365": "ME000",
}

NUTS_TO_NUTS3_2021 = {
    # Netherlands: 2024 → 2021; no 2024 conversion matrix
    "NL361": "NL332",
    "NL362": "NL333",
    "NL363": "NL337",
    "NL365": "NL33B",
    "NL366": "NL33C",
    # Not covered by the level-3 historical matrices
    "FRY5": "FRY50",
    "DE3": "DE300",
}

TO_NUTS3_2021 = {
    **GAUL_TO_NUTS3_2021,
    **NUTS_TO_NUTS3_2021,
}
