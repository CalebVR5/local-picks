import csv

from localpicks import enrich, hand_labels
from localpicks.db import connect, init_db

VOCAB = enrich.vocabulary()


def sheet(tmp_path, *rows):
    path = tmp_path / "hand_labels.csv"
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(hand_labels.COLUMNS)
        for tid, moods, energy, style, instruments in rows:
            writer.writerow([tid, "t", "s", "f", moods, energy, style, instruments, ""])
    return path


def test_choice_is_inside_the_evaluation_pool():
    ids = list(range(1, 1478))

    chosen = hand_labels.choose(ids)

    assert len(chosen) == hand_labels.SIZE
    assert set(chosen) <= set(enrich.batch_order(ids)[: hand_labels.POOL])


def test_valid_rows_are_read_and_blank_rows_skipped(tmp_path):
    path = sheet(tmp_path,
                 (1, "Calm; Mysterious", "low", "ambient", "piano;strings"),
                 (2, "", "", "", ""))  # fmt: skip

    labels, problems = hand_labels.read_sheet(path, VOCAB)

    assert problems == []
    assert labels[1].moods == ("calm", "mysterious")
    assert labels[1].style == "ambient"
    assert 2 not in labels


def test_problems_name_the_row_and_field(tmp_path):
    path = sheet(tmp_path,
                 (1, "calm;sad;dark;epic", "loud", "ambient", ""),
                 (2, "calm;unknown", "low", "dubstep;rock", "piano;piano"))  # fmt: skip

    labels, problems = hand_labels.read_sheet(path, VOCAB)

    assert labels == {}
    text = "\n".join(problems)
    for expected in ("row 2 (track 1): moods has 4 labels", "'loud' is not an allowed label",
                     "row 2 (track 1): instrumentation is empty", "unknown must stand alone",
                     "style has 2 labels", "instrumentation repeats a label"):  # fmt: skip
        assert expected in text


def test_write_sheet_never_overwrites(tmp_path):
    conn = connect(tmp_path / "t.db")
    init_db(conn)
    conn.execute("INSERT INTO tracks (track_id, file_path, file_hash, title)"
                 " VALUES (7, '7.mp3', 'h', 'Boss Theme')")  # fmt: skip
    path = tmp_path / "labels" / "hand_labels.csv"

    assert hand_labels.write_sheet(conn, [7], path)
    path.write_text(path.read_text() + "edited\n")
    assert not hand_labels.write_sheet(conn, [7], path)
    assert path.read_text().endswith("edited\n")
