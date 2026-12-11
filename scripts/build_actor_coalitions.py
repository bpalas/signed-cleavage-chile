"""
scripts/build_actor_coalitions.py
=================================
Etiqueta de bloque político (Cl4, anclaje organizacional) para los actores
recurrentes: elegibles en el plano (no neutrales, grado >= 5) en >= 5 semestres.

FUENTE Y ESTATUS DE LAS ETIQUETAS
  Las etiquetas se asignaron a partir del conocimiento general sobre la
  trayectoria pública de cada actor (partido o adscripción de gobierno
  predominante 2014-2026), NO de una base de datos externa. Deben ser VALIDADAS
  por el tesista antes de reportarse: columna `confianza` (alta/media) y
  `nota` para los casos discutibles. Cualquier corrección se hace editando el
  diccionario LABELS y re-corriendo este script.

Clases:
  izq   izquierda / centroizquierda (PC, FA y sus partidos, PS, PPD, PR, PL,
        FRVS, PH, independientes de gobiernos Bachelet II y Boric)
  der   derecha / centroderecha (UDI, RN, Evópoli, Republicanos, PSC, PNL,
        independientes de gobiernos Piñera)
  ctr   centro o trayectoria cambiante en el periodo (DC con salida hacia
        Demócratas/Amarillos, actores que cambian de bloque); se excluyen del
        test de anclaje por no tener un bloque estable 2014-2026

Salida: results/actor_coalitions.csv (actor tal como aparece en la red)
Uso:    set PYTHONIOENCODING=utf-8 && python scripts/build_actor_coalitions.py
"""

from __future__ import annotations


import pandas as pd

from signed_cleavage.data.loader import _name_key
from signed_cleavage.paths import RESULTS_DIR as RESULTS

MIN_PERIODS = 5

# nombre normalizado -> (bloque, confianza, nota)
LABELS = {
    "sebastian pinera": ("der", "alta", "RN; presidente 2010-14 y 2018-22"),
    "camilo escalona": ("izq", "alta", "PS; senador"),
    "rabindranath quinteros": ("izq", "alta", "PS; senador"),
    "javiera blanco": ("izq", "media", "independiente; ministra de Bachelet II (Trabajo, Justicia)"),
    "gabriel boric": ("izq", "alta", "Convergencia Social/FA; presidente 2022-26"),
    "matias walker": ("ctr", "alta", "DC -> Demócratas (2022)"),
    "camila vallejo": ("izq", "alta", "PC"),
    "michelle bachelet": ("izq", "alta", "PS; presidenta 2014-18"),
    "jose antonio kast": ("der", "alta", "UDI -> Republicanos"),
    "juan antonio coloma": ("der", "alta", "UDI"),
    "karol cariola": ("izq", "alta", "PC"),
    "manuel jose ossandon": ("der", "alta", "RN"),
    "francisco chahuan": ("der", "alta", "RN"),
    "alvaro elizalde": ("izq", "alta", "PS"),
    "giorgio jackson": ("izq", "alta", "RD/FA"),
    "ximena rincon": ("ctr", "alta", "DC -> Demócratas (2022)"),
    "felipe kast": ("der", "alta", "Evópoli"),
    "ricardo lagos weber": ("izq", "alta", "PPD"),
    "mario desbordes": ("der", "alta", "RN"),
    "hernan larrain": ("der", "alta", "UDI"),
    "yasna provoste": ("izq", "media", "DC; candidata de centroizquierda 2021"),
    "jaime bellolio": ("der", "alta", "UDI"),
    "javier macaya": ("der", "alta", "UDI"),
    "jaime quintana": ("izq", "alta", "PPD"),
    "carlos montes": ("izq", "alta", "PS"),
    "jorge alessandri": ("der", "alta", "UDI"),
    "diego schalper": ("der", "alta", "RN"),
    "guido girardi": ("izq", "alta", "PPD"),
    "daniel nunez": ("izq", "alta", "PC"),
    "guillermo teillier": ("izq", "alta", "PC"),
    "juan luis castro": ("izq", "alta", "PS"),
    "gonzalo winter": ("izq", "alta", "Convergencia Social/FA"),
    "pamela jiles": ("ctr", "media", "PH -> PDG; trayectoria cambiante"),
    "isabel allende": ("izq", "alta", "PS"),
    "andres allamand": ("der", "alta", "RN"),
    "juan ignacio latorre": ("izq", "alta", "RD/FA"),
    "ivan flores": ("ctr", "media", "DC"),
    "francisco huenchumilla": ("ctr", "media", "DC"),
    "guillermo ramirez": ("der", "alta", "UDI"),
    "diego ibanez": ("izq", "alta", "Convergencia Social/FA"),
    "francisco undurraga": ("der", "alta", "Evópoli"),
    "jacqueline van rysselberghe": ("der", "alta", "UDI"),
    "rodrigo galilea": ("der", "alta", "RN"),
    "alejandro navarro": ("izq", "alta", "PAIS/Progresistas"),
    "maite orsini": ("izq", "alta", "RD/FA"),
    "camila flores": ("der", "alta", "RN"),
    "jose miguel insulza": ("izq", "alta", "PS"),
    "andres chadwick": ("der", "alta", "UDI"),
    "jorge pizarro": ("ctr", "media", "DC"),
    "luciano cruz-coke": ("der", "alta", "Evópoli"),
    "cristian monckeberg": ("der", "alta", "RN"),
    "gael yeomans": ("izq", "alta", "Convergencia Social/FA"),
    "alfonso de urresti": ("izq", "alta", "PS"),
    "carolina toha": ("izq", "alta", "PPD; ministra Boric"),
    "mario marcel": ("izq", "media", "independiente; ministro de Hacienda Boric"),
    "paulina vodanovic": ("izq", "alta", "PS"),
    "daniel jadue": ("izq", "alta", "PC"),
    "jeannette jara": ("izq", "alta", "PC"),
    "raul soto": ("izq", "media", "PPD (ex-DC)"),
    "gabriel silber": ("ctr", "media", "DC"),
    "miguel mellado": ("der", "alta", "RN"),
    "andres longton": ("der", "alta", "RN"),
    "paulina nunez": ("der", "alta", "RN"),
    "beatriz sanchez": ("izq", "alta", "FA; candidata 2017"),
    "ivan moreira": ("der", "alta", "UDI"),
    "luz ebensperger": ("der", "alta", "UDI"),
    "maya fernandez": ("izq", "alta", "PS"),
    "carolina goic": ("ctr", "alta", "DC; candidata propia 2017"),
    "marcela cubillos": ("der", "alta", "UDI/ministra Piñera"),
    "fidel espinoza": ("izq", "alta", "PS"),
    "miguel crispi": ("izq", "alta", "RD/FA"),
    "antonia orellana": ("izq", "alta", "Convergencia Social/FA"),
    "camila rojas": ("izq", "alta", "Comunes/FA"),
    "daniel manouchehri": ("izq", "alta", "PS"),
    "diego paulsen": ("der", "alta", "RN"),
    "eric aedo": ("ctr", "media", "DC"),
    "iraci hassler": ("izq", "alta", "PC"),
    "pedro araya": ("izq", "media", "independiente pro-PPD"),
    "joaquin lavin": ("der", "alta", "UDI"),
    "leonardo soto": ("izq", "alta", "PS"),
    "juan pablo letelier": ("izq", "alta", "PS"),
    "pepe auth": ("izq", "media", "PPD -> independiente"),
    "juan santana": ("izq", "alta", "PS"),
    "evelyn matthei": ("der", "alta", "UDI"),
    "johannes kaiser": ("der", "alta", "Republicanos -> PNL"),
    "nicolas eyzaguirre": ("izq", "alta", "PPD; ministro Bachelet II"),
    "gonzalo blumel": ("der", "alta", "Evópoli; ministro Piñera"),
    "vlado mirosevic": ("izq", "alta", "PL"),
    "ignacio walker": ("ctr", "alta", "DC -> Demócratas"),
    "joanna perez": ("ctr", "alta", "DC -> Demócratas"),
    "lautaro carmona": ("izq", "alta", "PC"),
    "marcelo diaz": ("izq", "alta", "PS/Unir"),
    "nicolas grau": ("izq", "alta", "FA; ministro Boric"),
    "osvaldo andrade": ("izq", "alta", "PS"),
    "catalina perez": ("izq", "alta", "RD/FA"),
    "heraldo munoz": ("izq", "alta", "PPD"),
    "nicolas monckeberg": ("der", "alta", "RN"),
    "ximena ossandon": ("der", "alta", "RN"),
    "manuel monsalve": ("izq", "alta", "PS"),
    "rodolfo carter": ("der", "alta", "independiente ex-UDI"),
    "carmen hertz": ("izq", "alta", "PC"),
    "claudia mix": ("izq", "alta", "Comunes/FA"),
    "sergio bobadilla": ("der", "alta", "UDI"),
    "andres celis": ("der", "alta", "RN"),
    "rodrigo valdes": ("izq", "alta", "PPD; ministro Bachelet II"),
    "alejandro guillier": ("izq", "alta", "candidato Nueva Mayoría 2017"),
    "paula narvaez": ("izq", "alta", "PS"),
    "jaime mulet": ("izq", "alta", "FRVS"),
    "luis cordero": ("izq", "media", "independiente; ministro Boric"),
    "ximena aguilera": ("izq", "media", "independiente; ministra Boric"),
    "adriana munoz": ("izq", "alta", "PPD"),
    "felipe ward": ("der", "alta", "UDI"),
    "frank sauerbaum": ("der", "alta", "RN"),
    "nicolas cataldo": ("izq", "alta", "PC"),
    "arturo squella": ("der", "alta", "Republicanos"),
    "hugo gutierrez": ("izq", "alta", "PC"),
    "jaime manalich": ("der", "alta", "ministro Piñera"),
    "henry leal": ("der", "alta", "UDI"),
    "cecilia perez": ("der", "alta", "RN; ministra Piñera"),
    "ricardo lagos": ("izq", "alta", "PPD/PS; expresidente"),
    "fuad chahin": ("ctr", "media", "DC"),
    "jaime naranjo": ("izq", "alta", "PS"),
    "miguel angel calisto": ("ctr", "media", "DC -> independiente"),
    "adriana delpiano": ("izq", "alta", "PPD; ministra Bachelet II"),
    "cristina girardi": ("izq", "alta", "PPD"),
    "catalina del real": ("der", "alta", "RN"),
    "sebastian sichel": ("der", "alta", "candidato Chile Vamos 2021"),
    "andres jouannet": ("ctr", "media", "PR -> Amarillos"),
    "rojo edwards": ("der", "alta", "Republicanos/PSC"),
    "andres zaldivar": ("ctr", "media", "DC"),
    "alejandra sepulveda": ("izq", "media", "PRI -> FRVS"),
    "jaime araya": ("izq", "media", "PPD/independiente"),
    "izkia siches": ("izq", "alta", "ministra Boric"),
    "alberto espina": ("der", "alta", "RN; ministro Piñera"),
    "luis cuello": ("izq", "alta", "PC"),
    "fulvio rossi": ("ctr", "media", "PS -> Amarillos"),
    "gloria hutt": ("der", "alta", "Evópoli; ministra Piñera"),
    "ignacio briones": ("der", "alta", "Evópoli; ministro Piñera"),
    "jose miguel castro": ("der", "alta", "RN"),
    "alberto undurraga": ("ctr", "media", "DC"),
    "karla rubilar": ("der", "alta", "RN; ministra Piñera"),
    "marisela santibanez": ("izq", "media", "independiente/PC"),
    "marco enriquez-ominami": ("izq", "media", "PRO"),
    "marcos ilabaca": ("izq", "alta", "PS"),
    "patricio melero": ("der", "alta", "UDI"),
    "emilia schneider": ("izq", "alta", "Comunes/FA"),
    "pablo vidal": ("ctr", "media", "RD -> Nuevo Trato; cambia de bloque"),
    "fabiola campillai": ("izq", "media", "independiente de izquierda"),
    "lorena fries": ("izq", "alta", "Unir/FA"),
    "maria jose hoffmann": ("der", "alta", "UDI"),
    # Recurrentes desde la unificación de grafías con guion/espacio (9 dic 2026).
    "cristian labbe": ("der", "alta", "UDI; alcalde de Providencia"),
    "ignacio urrutia": ("der", "alta", "UDI -> Republicano"),
    "jorge duran": ("der", "media", "RN; diputado"),
    "jose garcia ruminot": ("der", "alta", "RN; senador"),
}


# Misma clave de identidad que la normalización del corpus (signed_cleavage.data.loader):
# ignora tildes, mayúsculas, guiones y espacios.
LABELS_BY_KEY = {_name_key(k): v for k, v in LABELS.items()}
assert len(LABELS_BY_KEY) == len(LABELS), "dos etiquetas comparten clave"


def main() -> None:
    d = pd.read_csv(RESULTS / "core_plane_temporal.csv")
    n = d.groupby("actor")["period"].nunique()
    actors = n[n >= MIN_PERIODS].index
    rows, missing = [], []
    for a in actors:
        lab = LABELS_BY_KEY.get(_name_key(a))
        if lab is None:
            missing.append(a)
            continue
        rows.append({"actor": a, "bloque": lab[0], "confianza": lab[1], "nota": lab[2],
                     "fuente": "conocimiento general; validar"})
    out = pd.DataFrame(rows)
    out.to_csv(RESULTS / "actor_coalitions.csv", index=False)
    print(f"Actores recurrentes: {len(actors)} | etiquetados: {len(out)} | sin etiqueta: {len(missing)}")
    if missing:
        print("Sin etiqueta:", missing)
    print(out["bloque"].value_counts().to_dict(), out["confianza"].value_counts().to_dict())


if __name__ == "__main__":
    main()
