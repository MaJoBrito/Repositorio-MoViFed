"""Limpia los paquetes EmotiBit y exporta EDA/PPG a su frecuencia nativa."""

import argparse
import glob
import os

import pandas as pd

from movifed.modalities.physiological.preprocessing import (
    TAGS_INTERES,
    parse_emotibit_csv,
    procesar_tag,
    graficar_crudo_vs_limpio,
)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, help="Carpeta externa con CSV crudos")
    parser.add_argument("--eda-output", required=True)
    parser.add_argument("--ppg-output", required=True)
    parser.add_argument("--no-plots", action="store_true")
    args = parser.parse_args(argv)
    carpeta_datos, carpeta_salida_eda, carpeta_salida_ppg = (
        args.input,
        args.eda_output,
        args.ppg_output,
    )
    sufijo_eda, sufijo_ppg = "_01", "_02"
    GENERAR_GRAFICAS = not args.no_plots

    if not os.path.exists(carpeta_salida_eda):
        os.makedirs(carpeta_salida_eda, exist_ok=True)
        print(
            f" La carpeta de salida EDA no existía, se ha creado automáticamente: {carpeta_salida_eda}"
        )

    if not os.path.exists(carpeta_salida_ppg):
        os.makedirs(carpeta_salida_ppg, exist_ok=True)
        print(
            f" La carpeta de salida PPG no existía, se ha creado automáticamente: {carpeta_salida_ppg}"
        )

    patron_busqueda = os.path.join(carpeta_datos, "*.csv")
    archivos_a_procesar = glob.glob(patron_busqueda)

    if not archivos_a_procesar:
        print(f" No se encontraron archivos .csv para procesar en: {carpeta_datos}")

    for ruta_completa_entrada in archivos_a_procesar:
        nombre_archivo = os.path.basename(ruta_completa_entrada)
        print(f"\n--- Leyendo desde: {ruta_completa_entrada} ---")

        data, t0_global = parse_emotibit_csv(ruta_completa_entrada, TAGS_INTERES)
        if t0_global is None:
            print(f" Archivo vacío o ilegible: '{nombre_archivo}'. Saltando...")
            continue

        # EDA
        # La componente fásica usa 0.05–1.0 Hz para separar la deriva tónica.
        eda_ea, fs_ea = procesar_tag(data, "EA", t0_global, "pasa_banda", lowcut=0.05, highcut=1.0)
        # La componente tónica conserva frecuencias menores que 0.05 Hz.
        eda_el, fs_el = procesar_tag(data, "EL", t0_global, "pasa_bajas", cutoff=0.05)

        # PPG: pasa banda de 0.7–3.5 Hz.
        ppg_pg, fs_pg = procesar_tag(data, "PG", t0_global, "pasa_banda", lowcut=0.7, highcut=3.5)
        ppg_pi, fs_pi = procesar_tag(data, "PI", t0_global, "pasa_banda", lowcut=0.7, highcut=3.5)
        ppg_pr, fs_pr = procesar_tag(data, "PR", t0_global, "pasa_banda", lowcut=0.7, highcut=3.5)

        for nombre_señal, fs_val in [
            ("EA", fs_ea),
            ("EL", fs_el),
            ("PG", fs_pg),
            ("PI", fs_pi),
            ("PR", fs_pr),
        ]:
            if fs_val:
                print(f"    fs calculada para {nombre_señal}: {fs_val:.2f} Hz")

        if ppg_pg.empty:
            print(f" Error: Sin datos de PPG Verde en '{nombre_archivo}'. Saltando archivo...")
            continue

        if GENERAR_GRAFICAS:
            graficar_crudo_vs_limpio(
                [
                    ("EDA Fásica (EA, pasa-banda 0.05-1Hz)", eda_ea),
                    ("EDA Tónica (EL, pasa-bajas 0.05Hz)", eda_el),
                    ("PPG Verde (PG)", ppg_pg),
                    ("PPG Infrarrojo (PI)", ppg_pi),
                    ("PPG Rojo (PR)", ppg_pr),
                ],
                nombre_archivo,
            )

        nombre_base, extension = os.path.splitext(nombre_archivo)

        def guardar_csv(df_base, columnas_extra, fs_dict, ruta_salida):
            df_out = df_base
            for df_signal, nombre_col in columnas_extra:
                if not df_signal.empty:
                    df_out = pd.merge_asof(
                        df_out,
                        df_signal[["Time_Sec", "Clean_Value"]].rename(
                            columns={"Clean_Value": nombre_col}
                        ),
                        on="Time_Sec",
                        direction="nearest",
                    )
                else:
                    print(
                        f"      Sin datos suficientes para {nombre_col}, se omite del CSV de salida."
                    )

            with open(ruta_salida, "w", newline="") as f:
                for columna, fs_val in fs_dict.items():
                    if columna in df_out.columns and fs_val is not None:
                        f.write(f"# fs_{columna}_Hz={fs_val:.4f}\n")
                df_out.to_csv(f, index=False)

        # CSV de EDA, a su fs nativa (~15 Hz)
        if not eda_ea.empty:
            eda_df_base = eda_ea[["Time_Sec", "Clean_Value"]].rename(
                columns={"Clean_Value": "EDA_Phasic"}
            )
            ruta_eda = os.path.join(carpeta_salida_eda, f"{nombre_base}{sufijo_eda}{extension}")
            guardar_csv(
                eda_df_base,
                [(eda_el, "EDA_Tonic")],
                {"EDA_Phasic": fs_ea, "EDA_Tonic": fs_el},
                ruta_eda,
            )
            print(f" EDA guardado en: '{ruta_eda}'!")
        else:
            print(f" Sin datos de EDA Fásica en '{nombre_archivo}'. No se genera CSV de EDA.")

        # PPG se exporta a su frecuencia nativa, aproximadamente 25 Hz.
        ppg_df_base = ppg_pg[["Time_Sec", "Clean_Value"]].rename(
            columns={"Clean_Value": "PPG_Green"}
        )
        ruta_ppg = os.path.join(carpeta_salida_ppg, f"{nombre_base}{sufijo_ppg}{extension}")
        guardar_csv(
            ppg_df_base,
            [(ppg_pi, "PPG_Infrared"), (ppg_pr, "PPG_Red")],
            {"PPG_Green": fs_pg, "PPG_Infrared": fs_pi, "PPG_Red": fs_pr},
            ruta_ppg,
        )
        print(f" PPG guardado en: '{ruta_ppg}'!")

    print(
        "\n ¡Lote automático terminado! Todos los archivos procesados están en tu carpeta de destino."
    )
    print("    Recuerda: para usar estos datos corregidos, apunta CARPETA_EDA/CARPETA_PPG")
    print(f"    de tu notebook de features a '{carpeta_salida_eda}' en vez de la carpeta original,")
    print(
        "    y vuelve a correr TODO el pipeline (features -> normalización -> etiquetas -> modelos)."
    )


if __name__ == "__main__":
    main()
