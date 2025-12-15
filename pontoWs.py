# app_horas_extras.py
# -*- coding: utf-8 -*-

import re
import unicodedata
from io import BytesIO
from datetime import datetime

import pandas as pd
import numpy as np  # <<< NOVO

import streamlit as st


# =========================================================
# Helpers de normalização e conversão
# =========================================================

def normalize_colname(name: str) -> str:
    """
    Normaliza nomes de colunas:
    - remove acentos
    - trim
    - colapsa espaços
    - tudo minúsculo
    """
    if not isinstance(name, str):
        return ""
    s = name.strip()
    s = unicodedata.normalize("NFD", s)
    s = "".join(ch for ch in s if unicodedata.category(ch) != "Mn")
    s = re.sub(r"\s+", " ", s)
    return s.lower()


CANONICAL_MAP = {
    "colaborador": "Colaborador",
    "cpf": "CPF",
    "data": "Data",
    "previstas": "Previstas",
    "trabalhadas": "Trabalhadas",
    "abonadas": "Abonadas",        # NOVO
    "atrasos": "Atrasos",
    "noturnas": "Noturnas",
    "hr. ficta": "Horas Fictas",
    "hr ficta": "Horas Fictas",
    "horas fictas": "Horas Fictas",
    "faltas": "Faltas",
}


def parse_time_to_timedelta(value):
    """
    Converte valores de horário (HH:MM, HH:MM:SS, float Excel, etc.)
    para pandas.Timedelta.
    """
    if pd.isna(value):
        return pd.NaT

    s = str(value).strip()

    if s == "" or s in {"-", "—", "–", "--", "nan", "None"}:
        return pd.NaT

    if isinstance(value, pd.Timedelta):
        return value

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

    try:
        f = float(s.replace(",", "."))
        return pd.to_timedelta(f, unit="D")
    except Exception:
        return pd.NaT


def format_timedelta(td: pd.Timedelta) -> str:
    """
    Formata Timedelta como HH:MM.
    Se vazio ou zero, retorna "00:00".
    (Pressupõe valor >= 0)
    """
    if pd.isna(td):
        return "00:00"

    total_seconds = int(td.total_seconds())
    if total_seconds < 0:
        total_seconds = 0

    hours, remainder = divmod(total_seconds, 3600)
    minutes, _ = divmod(remainder, 60)
    return f"{hours:02d}:{minutes:02d}"


def format_timedelta_signed(td: pd.Timedelta) -> str:
    """
    Formata Timedelta como (+/-)HH:MM.
    Usado para banco de horas / atrasos / 50 à pagar etc.
    """
    if pd.isna(td):
        return "00:00"

    total_seconds = int(td.total_seconds())
    sign = "-" if total_seconds < 0 else ""
    total_seconds = abs(total_seconds)

    hours, remainder = divmod(total_seconds, 3600)
    minutes, _ = divmod(remainder, 60)
    return f"{sign}{hours:02d}:{minutes:02d}"


# =========================================================
# Etapa 1 — Detectar cabeçalhos e montar tabela longa
# =========================================================

def _build_long_from_folha_ponto(raw: pd.DataFrame) -> pd.DataFrame:
    """
    Novo parser para o layout de 'Folha de Ponto' da imagem:

    DADOS DO COLABORADOR
    ...
    DIA / MÊS | PONTOS | TRABALHADAS | ABONO | PREVISTAS | SALDO

    Retorna um DF já no padrão:
    Colaborador, CPF, Data, Previstas, Trabalhadas, Abonadas, Faltas,...
    """
    # localizar blocos "DADOS DO COLABORADOR"
    mask_blocks = raw.apply(
        lambda r: r.astype(str).str.contains("DADOS DO COLABORADOR", na=False).any(),
        axis=1,
    )
    block_starts = [i for i in raw.index if mask_blocks[i]]
    if not block_starts:
        # não é esse layout
        return pd.DataFrame()

    n_rows, n_cols = raw.shape
    rows = []

    def find_header_row(start, end):
        for i in range(start, end):
            if raw.iloc[i].astype(str).str.contains("DIA / MÊS", na=False).any():
                return i
        return None

    def find_col_idx(header_row, label):
        row = raw.iloc[header_row].astype(str)
        hits = np.where(row.str.contains(label, case=False, na=False))[0]
        return int(hits[0]) if hits.size else None

    def extract_value_after_label(block_start, block_end, label):
        """
        Procura uma célula com 'label' e pega o próximo valor não vazio à direita.
        Ex.: 'Nome:' -> 'NICOLE ...'; 'CPF:' -> 1058...
        """
        for i in range(block_start, block_end):
            row = raw.iloc[i]
            srow = row.astype(str)
            for j, val in enumerate(srow):
                if label in str(val):
                    for k in range(j + 1, len(row)):
                        v = row[k]
                        if (not pd.isna(v)) and str(v).strip() != "":
                            return v
        return None

    for idx, start in enumerate(block_starts):
        end = block_starts[idx + 1] if idx + 1 < len(block_starts) else n_rows

        header_row = find_header_row(start, end)
        if header_row is None:
            continue

        # índices das colunas principais
        col_data = find_col_idx(header_row, "DIA / MÊS")
        col_pontos = find_col_idx(header_row, "PONTOS")
        col_trab = find_col_idx(header_row, "TRABALHADAS")
        col_abono = find_col_idx(header_row, "ABONO")
        col_prev = find_col_idx(header_row, "PREVISTAS")

        # informações do colaborador
        nome_val = extract_value_after_label(start, header_row, "Nome:")
        cpf_val = extract_value_after_label(start, header_row, "CPF:")

        # normaliza CPF como string
        cpf_str = ""
        if cpf_val is not None:
            try:
                if isinstance(cpf_val, (int, float)):
                    cpf_str = str(int(cpf_val))
                else:
                    cpf_str = str(cpf_val).strip()
            except Exception:
                cpf_str = str(cpf_val).strip()

        # linhas diárias (até encontrar "Total:")
        r = header_row + 1
        while r < end:
            v_data = raw.iloc[r, col_data] if col_data is not None else None

            if isinstance(v_data, str) and v_data.strip().startswith("Total"):
                break  # fim do quadro diário
            if pd.isna(v_data):
                r += 1
                continue

            data_val = v_data
            pontos_val = raw.iloc[r, col_pontos] if col_pontos is not None else None
            trab_val = raw.iloc[r, col_trab] if col_trab is not None else None
            abono_val = raw.iloc[r, col_abono] if col_abono is not None else None
            prev_val = raw.iloc[r, col_prev] if col_prev is not None else None

            # Faltas: se na coluna PONTOS tiver "FALTA", marcamos Faltas = Previstas
            faltas_val = None
            if isinstance(pontos_val, str) and "FALTA" in pontos_val.upper():
                faltas_val = prev_val

            rows.append(
                {
                    "Colaborador": str(nome_val).strip() if nome_val is not None else "",
                    "CPF": cpf_str,
                    "Data": data_val,
                    "Previstas": prev_val,
                    "Trabalhadas": trab_val,
                    "Abonadas": abono_val,
                    "Atrasos": None,         # será recalculado depois
                    "Noturnas": None,
                    "Horas Fictas": None,
                    "Faltas": faltas_val,
                }
            )
            r += 1

    return pd.DataFrame(rows)


def _build_long_from_solides(raw: pd.DataFrame) -> pd.DataFrame:
    """
    Parser antigo — relatório de Horas Extras exportado do Sólides.
    Mantido como fallback.
    """
    mask_previstas = raw.apply(
        lambda row: row.astype(str).str.contains("Previstas", case=False, na=False).any(),
        axis=1,
    )
    header_idx = [i for i in raw.index if mask_previstas[i]]

    if not header_idx:
        return pd.DataFrame()

    blocks = []
    for pos, h in enumerate(header_idx):
        next_h = header_idx[pos + 1] if pos + 1 < len(header_idx) else len(raw)
        header_row = raw.iloc[h]
        block = raw.iloc[h + 1: next_h].copy()
        block = block.dropna(how="all")
        if block.empty:
            continue
        block.columns = header_row.values
        blocks.append(block)

    if not blocks:
        return pd.DataFrame()

    long_df = pd.concat(blocks, ignore_index=True)
    return long_df


def detect_blocks_and_build_long(raw: pd.DataFrame) -> pd.DataFrame:
    """
    Decide automaticamente qual layout está sendo usado:

    1) Se encontrar 'DADOS DO COLABORADOR' -> usa parser de Folha de Ponto;
    2) Senão, tenta o parser antigo do relatório Sólides;
    3) Se nenhum funcionar, dispara erro explicando.
    """
    # tenta novo layout (Folha de Ponto)
    long_df = _build_long_from_folha_ponto(raw)
    if not long_df.empty:
        return long_df

    # se não for esse layout, tenta o formato antigo
    long_df = _build_long_from_solides(raw)
    if not long_df.empty:
        return long_df

    # se chegou aqui, nenhum formato bateu
    raise ValueError(
        "Não consegui identificar o layout do relatório.\n"
        "- Para Folha de Ponto, preciso da área 'DADOS DO COLABORADOR' com o quadro DIA / MÊS.\n"
        "- Para o modelo antigo, preciso das colunas com cabeçalho 'Previstas', 'Trabalhadas' etc."
    )


# =========================================================
# Etapa 2 — Semanas 26→25
# =========================================================

def classify_weeks(dates: pd.Series) -> pd.Series:
    """
    Classifica cada data em Semana 1..5 com a regra:

    - Semana 1: do dia 26 até o último dia do mês ANTERIOR.
      Ex.: 26/11 a 30/11.
    - No mês vigente:
        Semana 2: dias 01 a 07
        Semana 3: dias 08 a 14
        Semana 4: dias 15 a 21
        Semana 5: dias 22 em diante (22, 23, 24, 25...).
    """
    if dates.empty:
        return pd.Series(dtype="object")

    dts = pd.to_datetime(dates, errors="coerce")
    dts_norm = dts.dt.normalize()

    # lista de (ano, mês) presentes no relatório, em ordem
    ym_list = sorted({(d.year, d.month) for d in dts_norm.dropna()})
    if not ym_list:
        return pd.Series(["Semana 1"] * len(dts), index=dates.index)

    # mês anterior (onde começa o período, ex.: novembro)
    prev_year, prev_month = ym_list[0]

    # mês vigente (normalmente o segundo mês da lista)
    if len(ym_list) > 1:
        curr_year, curr_month = ym_list[1]
    else:
        curr_year, curr_month = prev_year, prev_month

    def _classify(d):
        if pd.isna(d):
            return None

        y, m, day = d.year, d.month, d.day

        # Semana 1: dias do mês anterior, do dia 26 até o fim
        if (y == prev_year) and (m == prev_month):
            if day >= 26:
                return "Semana 1"
            # se vier algo antes do dia 26, forçamos também para Semana 1
            return "Semana 1"

        # Semanas do mês vigente
        if (y == curr_year) and (m == curr_month):
            if 1 <= day <= 7:
                return "Semana 2"
            elif 8 <= day <= 14:
                return "Semana 3"
            elif 15 <= day <= 21:
                return "Semana 4"
            else:
                return "Semana 5"

        # Qualquer coisa fora desse range (caso raro) joga em Semana 5
        return "Semana 5"

    return dts_norm.apply(_classify)



# =========================================================
# Etapa 2.1 — Feriados nacionais e domingos (HE 100%)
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
# Etapa 3 — Limpeza, tipos, Atrasos e HE 50/70/100/Abono
# =========================================================

def clean_and_enrich(long_df: pd.DataFrame) -> pd.DataFrame:
    """
    Limpa e enriquece o DF com:
    - tipos corretos
    - atrasos (Trabalhadas - Previstas, se NEGATIVO)
    - HE 50/70/100
    - regras de feriado/domingo
    - regras de ABONADAS
    - semanas (26→25)
    """
    df = long_df.dropna(axis=1, how="all").copy()

    rename_map = {}
    for col in df.columns:
        canon = CANONICAL_MAP.get(normalize_colname(col))
        if canon:
            rename_map[col] = canon
    df = df.rename(columns=rename_map)

    required = ["Colaborador", "CPF", "Data", "Previstas", "Trabalhadas"]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(
            "Colunas obrigatórias ausentes no relatório tratado: "
            + ", ".join(missing)
        )

    # Colunas opcionais, incluindo ABONADAS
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

    # Conversão para Timedelta
    time_cols = [
        "Previstas",
        "Trabalhadas",
        "Abonadas",
        "Atrasos",
        "Noturnas",
        "Horas Fictas",
        "Faltas",
    ]
    for col in time_cols:
        df[f"{col}_td"] = df[col].apply(parse_time_to_timedelta)
        df[f"{col}_td"] = df[f"{col}_td"].fillna(pd.Timedelta(0))

    zero = pd.Timedelta(0)

    # ===== ATRASOS: Trabalhadas - Previstas (se NEGATIVO) =====
    df["Atrasos_td"] = df["Trabalhadas_td"] - df["Previstas_td"]
    df["Atrasos_td"] = df["Atrasos_td"].where(df["Atrasos_td"] < zero, zero)

    # Excedente (base HE) – sempre POSITIVO
    df["Excedente_td"] = df["Trabalhadas_td"] - df["Previstas_td"]
    df["Excedente_td"] = df["Excedente_td"].where(df["Excedente_td"] > zero, zero)

    # Domingo / feriado
    df["is_domingo"] = df["Data"].dt.dayofweek == 6
    df["is_feriado"] = df["Data"].apply(is_national_holiday)
    mask_especial = df["is_domingo"] | df["is_feriado"]
    mask_normal = ~mask_especial

    df["HE50_td"] = zero
    df["HE70_td"] = zero
    df["HE100_td"] = zero

    two_hours = pd.to_timedelta(2, unit="h")

    # Dias normais → 50/70
    df.loc[mask_normal, "HE50_td"] = df.loc[mask_normal, "Excedente_td"].clip(
        lower=zero, upper=two_hours
    )
    df.loc[mask_normal, "HE70_td"] = (
        df.loc[mask_normal, "Excedente_td"] - df.loc[mask_normal, "HE50_td"]
    ).clip(lower=zero)

    # Domingos/feriados → 100%
    df.loc[mask_especial, ["HE50_td", "HE70_td"]] = zero
    df.loc[mask_especial, "HE100_td"] = df.loc[mask_especial, "Excedente_td"]

    # ===== REGRA ESPECIAL: SEM PREVISTAS E TRABALHOU (escala 0) =====
    mask_sem_previstas = (
        (df["Previstas_td"] == zero)
        & (df["Trabalhadas_td"] > zero)
        & (~mask_especial)
    )
    df.loc[mask_sem_previstas, ["HE50_td", "HE70_td"]] = zero
    df.loc[mask_sem_previstas, "HE100_td"] = df.loc[mask_sem_previstas, "Excedente_td"]

    # ===== REGRAS DE ABONO =====
    # 1) Abonadas > 0 e NÃO trabalhou → não conta atraso nem banco
    mask_abono_sem_trabalho = (df["Abonadas_td"] > zero) & (df["Trabalhadas_td"] == zero)
    df.loc[
        mask_abono_sem_trabalho,
        ["Atrasos_td", "Excedente_td", "HE50_td", "HE70_td", "HE100_td"],
    ] = zero

    # 2) Abonadas > 0 e trabalhou > 0 → tudo que trabalhou vai pra 100%
    mask_abono_com_trabalho = (df["Abonadas_td"] > zero) & (df["Trabalhadas_td"] > zero)
    df.loc[mask_abono_com_trabalho, "Atrasos_td"] = zero
    df.loc[mask_abono_com_trabalho, "Excedente_td"] = df.loc[
        mask_abono_com_trabalho, "Trabalhadas_td"
    ]
    df.loc[mask_abono_com_trabalho, ["HE50_td", "HE70_td"]] = zero
    df.loc[mask_abono_com_trabalho, "HE100_td"] = df.loc[
        mask_abono_com_trabalho, "Excedente_td"
    ]

    # ======================================================

    df["Semana"] = classify_weeks(df["Data"])

    df = df.sort_values(["Colaborador", "Data"]).reset_index(drop=True)
    return df


# =========================================================
# Etapa 4 — Abas Semanais, Resumo e Matinal
# =========================================================

def build_weekly_sheets(df: pd.DataFrame) -> dict:
    """
    Cria DataFrames para cada aba semanal:

    - Uma linha por dia (detalhe)
    - + uma linha de TOTAL logo abaixo de cada colaborador

    Nas abas Semana 1..5 NÃO exibimos:
    - Abonadas
    - Faltas
    - Horas Fictas

    Mas essas colunas continuam existindo internamente para os cálculos.
    """
    weeks = {}
    zero = pd.Timedelta(0)

    for i in range(1, 6):
        wname = f"Semana {i}"
        sub = df[df["Semana"] == wname].copy()

        if sub.empty:
            # aba vazia com colunas certas (sem Abonadas / Faltas / Horas Fictas)
            out = pd.DataFrame(
                columns=[
                    "Semana",
                    "Colaborador",
                    "CPF",
                    "Data",
                    "Previstas",
                    "Trabalhadas",
                    "Atrasos",
                    "HE 50%",
                    "HE 70%",
                    "HE 100%",
                    "Noturnas",
                ]
            )
            weeks[wname] = out
            continue

        # ordena por colaborador + data
        sub = sub.sort_values(["Colaborador", "CPF", "Data"]).reset_index(drop=True)

        linhas = []

        # agrupa por colaborador + CPF para colocar TOTAL embaixo
        for (colab, cpf), g in sub.groupby(["Colaborador", "CPF"], sort=False):

            # --- 1) linhas diárias ---
            for _, r in g.iterrows():
                # TRABALHADAS para exibição:
                # se tiver ABONO e nenhuma hora trabalhada, mostrar Abonadas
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

            # --- 2) linha TOTAL do colaborador na semana ---
            soma_prev = g["Previstas_td"].sum()
            soma_atra = g["Atrasos_td"].sum()          # NEGATIVO
            soma_he50 = g["HE50_td"].sum()             # 50% BRUTO
            soma_he70 = g["HE70_td"].sum()
            soma_he100 = g["HE100_td"].sum()
            soma_not = g["Noturnas_td"].sum()

            # Trabalhadas TOTAL para exibição (replicando abono nos dias sem trabalho)
            worked_display_series = g["Trabalhadas_td"].copy()
            mask_abono_sem_trab = (g["Abonadas_td"] > zero) & (g["Trabalhadas_td"] == zero)
            worked_display_series = worked_display_series.where(
                ~mask_abono_sem_trab,
                g["Abonadas_td"]
            )
            soma_trab_display = worked_display_series.sum()

            # Total 50 semanal (líquido) = 50 BRUTO + ATRASOS (negativo)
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

        out = pd.DataFrame(linhas)
        weeks[wname] = out

    return weeks


def build_resumo(df: pd.DataFrame) -> pd.DataFrame:
    """
    Aba 'Resumo Geral' espelhando o quadro da planilha.
    """
    grp = df.groupby(["Colaborador", "CPF"], as_index=False)[
        [
            "Previstas_td",
            "Trabalhadas_td",
            "Abonadas_td",
            "HE50_td",
            "HE70_td",
            "HE100_td",
            "Atrasos_td",
            "Faltas_td",
            "Noturnas_td",
        ]
    ].sum()

    atrasos_total_td = grp["Atrasos_td"]
    total50_bruto_td = grp["HE50_td"]
    grp["Total50_td"] = total50_bruto_td + atrasos_total_td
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
    out["Atrasos (F)"] = atrasos_total_td.apply(format_timedelta_signed)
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
    """
    Aba 'Matinal' (por Colaborador + DIA).
    """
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
    """
    Gera o Excel final em memória.
    """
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
# Interface Streamlit
# =========================================================

def main():
    st.set_page_config(
        page_title="WS | Processador de Horas Extras",
        layout="wide",
    )

    st.title("📊 Processador de Jornada Geral – WS Transportes")
    st.markdown(
        """
Este aplicativo lê o **relatório bruto de Horas Extras / Folha de Ponto** (.xlsx),
detecta automaticamente o cabeçalho real e calcula **HE 50% / HE 70% / HE 100%**
com as regras que você já definiu.

- Se for o modelo novo (Folha de Ponto), ele lê de **DIA / MÊS, TRABALHADAS, ABONO, PREVISTAS**;
- Se for o modelo antigo do Sólides, continua funcionando igual.
        """
    )

    uploaded_file = st.file_uploader(
        "Envie o relatório de Horas Extras / Folha de Ponto (.xlsx)",
        type=["xlsx"],
    )

    if uploaded_file is None:
        st.info("⬆️ Envie um arquivo .xlsx para iniciar o processamento.")
        return

    try:
        raw = pd.read_excel(uploaded_file, sheet_name=0, header=None, dtype=str)
        long_df = detect_blocks_and_build_long(raw)
        df_final = clean_and_enrich(long_df)

        st.success("✅ Arquivo processado com sucesso!")

        st.subheader("Prévia dos dados tratados")
        preview_cols = ["Colaborador", "CPF", "Data", "Semana"]
        st.dataframe(df_final[preview_cols].head(50))

        excel_bytes = generate_excel_bytes(df_final)

        st.download_button(
            label="⬇️ Baixar Excel completo (HorasExtras_WS_Completo.xlsx)",
            data=excel_bytes,
            file_name="HorasExtras_WS_Completo.xlsx",
            mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        )

    except Exception as e:
        st.error(f"⚠️ Erro ao processar o arquivo: {e}")


if __name__ == "__main__":
    main()
