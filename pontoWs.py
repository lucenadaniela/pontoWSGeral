# app_horas_extras.py
# -*- coding: utf-8 -*-

import re
import unicodedata
from io import BytesIO

import numpy as np
import pandas as pd
import streamlit as st


# =========================================================
# Normalização de texto (pra bater cabeçalho sem sofrer)
# =========================================================
def _norm_text(x) -> str:
    if x is None or (isinstance(x, float) and pd.isna(x)):
        return ""
    s = str(x).strip()
    s = unicodedata.normalize("NFD", s)
    s = "".join(ch for ch in s if unicodedata.category(ch) != "Mn")  # remove acentos
    s = re.sub(r"\s+", " ", s)
    return s.upper()


# =========================================================
# Conversões de tempo
# =========================================================
def parse_time_to_timedelta(value):
    if pd.isna(value):
        return pd.NaT

    if isinstance(value, pd.Timedelta):
        return value

    s = str(value).strip()

    if s == "" or s in {"-", "—", "–", "--", "nan", "None"}:
        return pd.NaT

    if re.match(r"^\d{1,2}:\d{2}$", s):
        try:
            h, m = map(int, s.split(":"))
            return pd.Timedelta(hours=h, minutes=m)
        except Exception:
            return pd.NaT

    if re.match(r"^\d{1,2}:\d{2}:\d{2}$", s):
        try:
            h, m, sec = map(int, s.split(":"))
            return pd.Timedelta(hours=h, minutes=m, seconds=sec)
        except Exception:
            return pd.NaT

    td = pd.to_timedelta(s, errors="coerce")
    if not pd.isna(td):
        return td

    # Excel float (dias)
    try:
        f = float(s.replace(",", "."))
        return pd.to_timedelta(f, unit="D")
    except Exception:
        return pd.NaT


def format_timedelta(td: pd.Timedelta) -> str:
    if pd.isna(td):
        return "00:00"
    total_seconds = int(td.total_seconds())
    if total_seconds < 0:
        total_seconds = 0
    hours, remainder = divmod(total_seconds, 3600)
    minutes, _ = divmod(remainder, 60)
    return f"{hours:02d}:{minutes:02d}"


def format_timedelta_signed(td: pd.Timedelta) -> str:
    if pd.isna(td):
        return "00:00"
    total_seconds = int(td.total_seconds())
    sign = "-" if total_seconds < 0 else ""
    total_seconds = abs(total_seconds)
    hours, remainder = divmod(total_seconds, 3600)
    minutes, _ = divmod(remainder, 60)
    return f"{sign}{hours:02d}:{minutes:02d}"


# =========================================================
# Parser - Folha de Ponto (layout novo)
# =========================================================
def _build_long_from_folha_ponto(raw: pd.DataFrame) -> pd.DataFrame:
    # localizar blocos "DADOS DO COLABORADOR"
    mask_blocks = raw.apply(
        lambda r: r.astype(str).str.contains("DADOS DO COLABORADOR", na=False).any(),
        axis=1,
    )
    block_starts = [i for i in raw.index if bool(mask_blocks.loc[i])]
    if not block_starts:
        return pd.DataFrame()

    n_rows, _ = raw.shape
    rows = []

    def find_header_row(start, end):
        target = "DIA / MES"
        for i in range(start, end):
            row_norm = raw.iloc[i].apply(_norm_text).tolist()
            if any(target in v for v in row_norm):
                return i
        return None

    def find_col_idx_any(header_row, labels):
        row_norm = raw.iloc[header_row].apply(_norm_text).tolist()
        labels_norm = [_norm_text(l) for l in labels]
        for j, cell in enumerate(row_norm):
            for lab in labels_norm:
                if lab and lab in cell:
                    return j
        return None

    def extract_value_after_label(block_start, block_end, label):
        label_norm = _norm_text(label)
        for i in range(block_start, block_end):
            row = raw.iloc[i]
            row_norm = row.apply(_norm_text).tolist()
            for j, cell in enumerate(row_norm):
                if label_norm in cell:
                    for k in range(j + 1, len(row)):
                        v = row.iloc[k]
                        if (not pd.isna(v)) and str(v).strip() != "":
                            return v
        return None

    for idx, start in enumerate(block_starts):
        end = block_starts[idx + 1] if idx + 1 < len(block_starts) else n_rows

        header_row = find_header_row(start, end)
        if header_row is None:
            continue

        col_data = find_col_idx_any(header_row, ["DIA / MÊS", "DIA/MÊS", "DIA MES", "DIA"])
        col_pontos = find_col_idx_any(header_row, ["PONTOS", "PONTO"])
        col_trab = find_col_idx_any(header_row, ["TRABALHADAS", "TRABALHADA", "TRABALHAD"])
        col_abono = find_col_idx_any(header_row, ["ABONO", "ABON"])
        col_prev = find_col_idx_any(header_row, ["PREVISTAS", "PREVISTA", "PREVIST"])

        missing_cols = []
        if col_data is None:
            missing_cols.append("DIA / MÊS")
        if col_trab is None:
            missing_cols.append("TRABALHADA(S)")
        if col_prev is None:
            missing_cols.append("PREVISTA(S)")

        if missing_cols:
            header_preview = raw.iloc[header_row].tolist()
            raise ValueError(
                "Encontrei o bloco 'DADOS DO COLABORADOR', mas não localizei: "
                + ", ".join(missing_cols)
                + f"\n\nLinha do cabeçalho (idx {header_row}):\n{header_preview}"
            )

        nome_val = extract_value_after_label(start, header_row, "Nome:")
        cpf_val = extract_value_after_label(start, header_row, "CPF:")

        cpf_str = ""
        if cpf_val is not None:
            try:
                if isinstance(cpf_val, (int, float)):
                    cpf_str = str(int(cpf_val))
                else:
                    cpf_str = str(cpf_val).strip()
            except Exception:
                cpf_str = str(cpf_val).strip()

        r = header_row + 1
        while r < end:
            v_data = raw.iloc[r, col_data]

            if isinstance(v_data, str) and v_data.strip().startswith("Total"):
                break

            if pd.isna(v_data) or str(v_data).strip() == "":
                r += 1
                continue

            pontos_val = raw.iloc[r, col_pontos] if col_pontos is not None else None
            trab_val = raw.iloc[r, col_trab]
            abono_val = raw.iloc[r, col_abono] if col_abono is not None else None
            prev_val = raw.iloc[r, col_prev]

            faltas_val = None
            if isinstance(pontos_val, str) and "FALTA" in pontos_val.upper():
                faltas_val = prev_val

            rows.append(
                {
                    "Colaborador": str(nome_val).strip() if nome_val is not None else "",
                    "CPF": cpf_str,
                    "Data": v_data,
                    "Previstas": prev_val,
                    "Trabalhadas": trab_val,
                    "Abonadas": abono_val,
                    "Atrasos": None,
                    "Noturnas": None,
                    "Horas Fictas": None,
                    "Faltas": faltas_val,
                }
            )
            r += 1

    return pd.DataFrame(rows)


# =========================================================
# Parser - Sólides (layout antigo) - fallback
# =========================================================
def _build_long_from_solides(raw: pd.DataFrame) -> pd.DataFrame:
    mask_previstas = raw.apply(
        lambda row: row.astype(str).str.contains("Previstas", case=False, na=False).any(),
        axis=1,
    )
    header_idx = [i for i in raw.index if bool(mask_previstas.loc[i])]
    if not header_idx:
        return pd.DataFrame()

    blocks = []
    for pos, h in enumerate(header_idx):
        next_h = header_idx[pos + 1] if pos + 1 < len(header_idx) else len(raw)
        header_row = raw.iloc[h]
        block = raw.iloc[h + 1 : next_h].copy()
        block = block.dropna(how="all")
        if block.empty:
            continue
        block.columns = header_row.values
        blocks.append(block)

    if not blocks:
        return pd.DataFrame()

    return pd.concat(blocks, ignore_index=True)


def detect_blocks_and_build_long(raw: pd.DataFrame) -> pd.DataFrame:
    long_df = _build_long_from_folha_ponto(raw)
    if not long_df.empty:
        return long_df

    long_df = _build_long_from_solides(raw)
    if not long_df.empty:
        return long_df

    raise ValueError(
        "Não consegui identificar o layout do relatório.\n"
        "- Para Folha de Ponto: preciso do bloco 'DADOS DO COLABORADOR' e tabela com 'DIA / MÊS'.\n"
        "- Para Sólides antigo: preciso de cabeçalho com 'Previstas', 'Trabalhadas' etc."
    )


# =========================================================
# Semanas 26→25
# =========================================================
def classify_weeks(dates: pd.Series) -> pd.Series:
    if dates.empty:
        return pd.Series(dtype="object")

    dts = pd.to_datetime(dates, errors="coerce")
    dts_norm = dts.dt.normalize()

    ym_list = sorted({(d.year, d.month) for d in dts_norm.dropna()})
    if not ym_list:
        return pd.Series(["Semana 1"] * len(dts), index=dates.index)

    prev_year, prev_month = ym_list[0]
    if len(ym_list) > 1:
        curr_year, curr_month = ym_list[1]
    else:
        curr_year, curr_month = prev_year, prev_month

    def _classify(d):
        if pd.isna(d):
            return None
        y, m, day = d.year, d.month, d.day

        if (y == prev_year) and (m == prev_month):
            return "Semana 1"

        if (y == curr_year) and (m == curr_month):
            if 1 <= day <= 7:
                return "Semana 2"
            elif 8 <= day <= 14:
                return "Semana 3"
            elif 15 <= day <= 21:
                return "Semana 4"
            else:
                return "Semana 5"

        return "Semana 5"

    return dts_norm.apply(_classify)


# =========================================================
# Feriados nacionais e domingos (HE 100%)
# =========================================================
NATIONAL_HOLIDAYS = {
    (1, 1),
    (4, 21),
    (5, 1),
    (9, 7),
    (10, 12),
    (11, 2),
    (11, 15),
    (11, 20),
    (12, 25),
}


def is_national_holiday(date_value) -> bool:
    if pd.isna(date_value):
        return False
    d = pd.Timestamp(date_value)
    return (d.month, d.day) in NATIONAL_HOLIDAYS


# =========================================================
# Limpeza + regras HE
# =========================================================
def clean_and_enrich(long_df: pd.DataFrame) -> pd.DataFrame:
    df = long_df.dropna(axis=1, how="all").copy()

    required = ["Colaborador", "CPF", "Data", "Previstas", "Trabalhadas"]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError("Colunas obrigatórias ausentes: " + ", ".join(missing))

    for opt in ["Abonadas", "Atrasos", "Noturnas", "Horas Fictas", "Faltas"]:
        if opt not in df.columns:
            df[opt] = pd.NA

    df = df[
        [
            "Colaborador",
            "CPF",
            "Data",
            "Previstas",
            "Trabalhadas",
            "Abonadas",
            "Atrasos",
            "Noturnas",
            "Horas Fictas",
            "Faltas",
        ]
    ].copy()

    df["Data"] = pd.to_datetime(df["Data"], errors="coerce")
    df = df[~df["Data"].isna()].copy()

    df["Colaborador"] = df["Colaborador"].astype(str).str.strip()
    df["CPF"] = df["CPF"].astype(str).str.strip()

    time_cols = ["Previstas", "Trabalhadas", "Abonadas", "Atrasos", "Noturnas", "Horas Fictas", "Faltas"]
    for col in time_cols:
        df[f"{col}_td"] = df[col].apply(parse_time_to_timedelta).fillna(pd.Timedelta(0))

    zero = pd.Timedelta(0)

    # Atrasos (negativo vira atraso, exibido como -HH:MM)
    df["Atrasos_td"] = df["Trabalhadas_td"] - df["Previstas_td"]
    df["Atrasos_td"] = df["Atrasos_td"].where(df["Atrasos_td"] < zero, zero)

    # Excedente (positivo)
    df["Excedente_td"] = df["Trabalhadas_td"] - df["Previstas_td"]
    df["Excedente_td"] = df["Excedente_td"].where(df["Excedente_td"] > zero, zero)

    df["is_domingo"] = df["Data"].dt.dayofweek == 6
    df["is_feriado"] = df["Data"].apply(is_national_holiday)
    mask_especial = df["is_domingo"] | df["is_feriado"]
    mask_normal = ~mask_especial

    df["HE50_td"] = zero
    df["HE70_td"] = zero
    df["HE100_td"] = zero

    two_hours = pd.to_timedelta(2, unit="h")

    # normal: 50 até 2h, resto 70
    df.loc[mask_normal, "HE50_td"] = df.loc[mask_normal, "Excedente_td"].clip(lower=zero, upper=two_hours)
    df.loc[mask_normal, "HE70_td"] = (df.loc[mask_normal, "Excedente_td"] - df.loc[mask_normal, "HE50_td"]).clip(lower=zero)

    # domingo/feriado: tudo 100
    df.loc[mask_especial, ["HE50_td", "HE70_td"]] = zero
    df.loc[mask_especial, "HE100_td"] = df.loc[mask_especial, "Excedente_td"]

    # sem previstas e trabalhou (escala 0) -> 100 (se não for domingo/feriado)
    mask_sem_previstas = (df["Previstas_td"] == zero) & (df["Trabalhadas_td"] > zero) & (~mask_especial)
    df.loc[mask_sem_previstas, ["HE50_td", "HE70_td"]] = zero
    df.loc[mask_sem_previstas, "HE100_td"] = df.loc[mask_sem_previstas, "Excedente_td"]

    # regras de abono
    mask_abono_sem_trabalho = (df["Abonadas_td"] > zero) & (df["Trabalhadas_td"] == zero)
    df.loc[mask_abono_sem_trabalho, ["Atrasos_td", "Excedente_td", "HE50_td", "HE70_td", "HE100_td"]] = zero

    mask_abono_com_trabalho = (df["Abonadas_td"] > zero) & (df["Trabalhadas_td"] > zero)
    df.loc[mask_abono_com_trabalho, "Atrasos_td"] = zero
    df.loc[mask_abono_com_trabalho, "Excedente_td"] = df.loc[mask_abono_com_trabalho, "Trabalhadas_td"]
    df.loc[mask_abono_com_trabalho, ["HE50_td", "HE70_td"]] = zero
    df.loc[mask_abono_com_trabalho, "HE100_td"] = df.loc[mask_abono_com_trabalho, "Excedente_td"]

    df["Semana"] = classify_weeks(df["Data"])
    return df.sort_values(["Colaborador", "Data"]).reset_index(drop=True)


# =========================================================
# Abas do Excel
# =========================================================
def build_weekly_sheets(df: pd.DataFrame) -> dict:
    weeks = {}
    zero = pd.Timedelta(0)

    for i in range(1, 6):
        wname = f"Semana {i}"
        sub = df[df["Semana"] == wname].copy()

        if sub.empty:
            weeks[wname] = pd.DataFrame(
                columns=["Semana","Colaborador","CPF","Data","Previstas","Trabalhadas","Atrasos","HE 50%","HE 70%","HE 100%","Noturnas"]
            )
            continue

        sub = sub.sort_values(["Colaborador", "CPF", "Data"]).reset_index(drop=True)
        linhas = []

        for (colab, cpf), g in sub.groupby(["Colaborador", "CPF"], sort=False):
            for _, r in g.iterrows():
                worked_display = r["Trabalhadas_td"]
                if (r["Abonadas_td"] > zero) and (r["Trabalhadas_td"] == zero):
                    worked_display = r["Abonadas_td"]

                linhas.append(
                    {
                        "Semana": r["Semana"],
                        "Colaborador": r["Colaborador"],
                        "CPF": r["CPF"],
                        "Data": r["Data"].date(),
                        "Previstas": format_timedelta(r["Previstas_td"]),
                        "Trabalhadas": format_timedelta(worked_display),
                        "Atrasos": format_timedelta_signed(r["Atrasos_td"]),
                        "HE 50%": format_timedelta(r["HE50_td"]),
                        "HE 70%": format_timedelta(r["HE70_td"]),
                        "HE 100%": format_timedelta(r["HE100_td"]),
                        "Noturnas": format_timedelta(r["Noturnas_td"]),
                    }
                )

            soma_prev = g["Previstas_td"].sum()
            soma_atra = g["Atrasos_td"].sum()
            soma_he50 = g["HE50_td"].sum()
            soma_he70 = g["HE70_td"].sum()
            soma_he100 = g["HE100_td"].sum()
            soma_not = g["Noturnas_td"].sum()

            worked_display_series = g["Trabalhadas_td"].copy()
            mask_abono_sem_trab = (g["Abonadas_td"] > zero) & (g["Trabalhadas_td"] == zero)
            worked_display_series = worked_display_series.where(~mask_abono_sem_trab, g["Abonadas_td"])
            soma_trab_display = worked_display_series.sum()

            # 50 líquido semanal = HE50 + atrasos (atraso é negativo)
            total50_semana_td = soma_he50 + soma_atra

            linhas.append(
                {
                    "Semana": wname,
                    "Colaborador": f"{colab} - TOTAL",
                    "CPF": cpf,
                    "Data": "",
                    "Previstas": format_timedelta(soma_prev),
                    "Trabalhadas": format_timedelta(soma_trab_display),
                    "Atrasos": format_timedelta_signed(soma_atra),
                    "HE 50%": format_timedelta_signed(total50_semana_td),
                    "HE 70%": format_timedelta(soma_he70),
                    "HE 100%": format_timedelta(soma_he100),
                    "Noturnas": format_timedelta(soma_not),
                }
            )

        weeks[wname] = pd.DataFrame(linhas)

    return weeks


def build_resumo(df: pd.DataFrame) -> pd.DataFrame:
    grp = df.groupby(["Colaborador", "CPF"], as_index=False)[
        ["Previstas_td","Trabalhadas_td","Abonadas_td","HE50_td","HE70_td","HE100_td","Atrasos_td","Faltas_td","Noturnas_td"]
    ].sum()

    grp["Total50_td"] = grp["HE50_td"] + grp["Atrasos_td"]
    grp["Total70_td"] = grp["HE70_td"]
    grp["Total100_td"] = grp["HE100_td"]
    grp["Geral_td"] = grp["Total50_td"] + grp["Total70_td"] + grp["Total100_td"]
    grp["Meio_Geral_td"] = grp["Geral_td"] / 2
    grp["Setenta_Cem_td"] = grp["Total70_td"] + grp["Total100_td"]
    grp["Cinq_Pagar_td"] = grp["Meio_Geral_td"] - grp["Setenta_Cem_td"]

    trab_com_abono_td = grp["Trabalhadas_td"] + grp["Abonadas_td"]

    out = pd.DataFrame()
    out["Colaborador"] = grp["Colaborador"]
    out["CPF"] = grp["CPF"]
    out["Previstas(D)"] = grp["Previstas_td"].apply(format_timedelta)
    out["Trabalhadas (E)"] = trab_com_abono_td.apply(format_timedelta)
    out["Atrasos (F)"] = grp["Atrasos_td"].apply(format_timedelta_signed)
    out["Total 50 (G)"] = grp["Total50_td"].apply(format_timedelta_signed)
    out["Total 70 (H)"] = grp["Total70_td"].apply(format_timedelta)
    out["Total 100 (I)"] = grp["Total100_td"].apply(format_timedelta)
    out["GERAL (J)"] = grp["Geral_td"].apply(format_timedelta)
    out["Noturnas (K)"] = grp["Noturnas_td"].apply(format_timedelta)
    out["1/2 GERAL"] = grp["Meio_Geral_td"].apply(format_timedelta)
    out["70 + 100"] = grp["Setenta_Cem_td"].apply(format_timedelta)
    out["50 À PG"] = grp["Cinq_Pagar_td"].apply(format_timedelta_signed)
    return out.sort_values("Colaborador").reset_index(drop=True)


def build_matinal(df: pd.DataFrame) -> pd.DataFrame:
    grp = df.groupby(["Colaborador", "CPF", "Data"], as_index=False)[
        ["Previstas_td", "Trabalhadas_td", "HE50_td", "HE70_td", "HE100_td"]
    ].sum()

    out = pd.DataFrame()
    out["Colaborador"] = grp["Colaborador"]
    out["CPF"] = grp["CPF"]
    out["Data"] = grp["Data"].dt.date
    out["Previstas"] = grp["Previstas_td"].apply(format_timedelta)
    out["Trabalhadas"] = grp["Trabalhadas_td"].apply(format_timedelta)
    out["HE 50%"] = grp["HE50_td"].apply(format_timedelta)
    out["HE 70%"] = grp["HE70_td"].apply(format_timedelta)
    out["HE 100%"] = grp["HE100_td"].apply(format_timedelta)
    return out.sort_values(["Colaborador", "Data"]).reset_index(drop=True)


def generate_excel_bytes(df: pd.DataFrame) -> bytes:
    weeks = build_weekly_sheets(df)
    resumo = build_resumo(df)
    matinal = build_matinal(df)

    output = BytesIO()
    with pd.ExcelWriter(output) as writer:
        for wname, wdf in weeks.items():
            wdf.to_excel(writer, sheet_name=wname, index=False)
        resumo.to_excel(writer, sheet_name="Resumo Geral", index=False)
        matinal.to_excel(writer, sheet_name="Matinal", index=False)

    output.seek(0)
    return output.getvalue()


# =========================================================
# Streamlit UI
# =========================================================
def main():
    st.set_page_config(page_title="WS | Processador de Horas Extras", layout="wide")
    st.title("📊 Processador de Jornada Geral – WS Transportes")

    uploaded_file = st.file_uploader("Envie o relatório (.xlsx)", type=["xlsx"])
    if uploaded_file is None:
        st.info("⬆️ Envie um arquivo .xlsx para iniciar.")
        return

    try:
        raw = pd.read_excel(uploaded_file, sheet_name=0, header=None)
        long_df = detect_blocks_and_build_long(raw)
        df_final = clean_and_enrich(long_df)

        st.success("✅ Arquivo processado com sucesso!")
        st.dataframe(df_final[["Colaborador", "CPF", "Data", "Semana"]].head(50))

        excel_bytes = generate_excel_bytes(df_final)
        st.download_button(
            label="⬇️ Baixar Excel (HorasExtras_WS_Completo.xlsx)",
            data=excel_bytes,
            file_name="HorasExtras_WS_Completo.xlsx",
            mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        )

    except Exception as e:
        st.error("⚠️ Erro ao processar o arquivo. Detalhes abaixo:")
        st.exception(e)


if __name__ == "__main__":
    main()
