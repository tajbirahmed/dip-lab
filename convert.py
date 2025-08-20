# save this output as questions.tex
with open("questions.txt", "r") as f_in, open("questions.tex", "w") as f_out:
    for line in f_in:
        if line.strip():
            qnum = line.strip().split(".")[0][1:]  # Extract number after Q
            question_text = line.strip().split(".", 1)[1].strip()
            f_out.write(f"\\def\\q{qnum}{{{question_text}}}\n")
