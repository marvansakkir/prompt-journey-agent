import os
import subprocess


def add_to_order(item, items=[]):
    items.append(item)
    return items


def save_receipt(folder, filename, content):
    file_path = os.path.join(folder, filename)
    f = open(file_path, "w", encoding="utf-8")
    f.write(content)
    f.close()


def archive_receipt(filename):
    command = f"zip -j archive.zip {filename}"
    subprocess.run(command, shell=True, check=True)
