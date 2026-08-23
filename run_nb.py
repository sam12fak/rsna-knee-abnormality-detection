import nbformat
from nbclient import NotebookClient

nb_path = "notebooks/rsna_knee_efficient_solution.ipynb"
with open(nb_path, "r", encoding="utf-8") as f:
    nb = nbformat.read(f, as_version=4)

client = NotebookClient(nb, timeout=600, kernel_name="python3")
print(f"[*] Executing notebook {nb_path}...")
client.execute()

with open(nb_path, "w", encoding="utf-8") as f:
    nbformat.write(nb, f)

print(f"[+] Successfully executed all cells and updated {nb_path} with outputs!")
