import os
import yaml

# read all text files in current directory, eval python

with open("corners.txt", "r") as f:
    corners = eval(f.read())

top_left = corners[0]
top_right = corners[1]
bottom_right = corners[2]
bottom_left = corners[3]


def read_files():
    to_yaml = dict()
    for filename in os.listdir("."):
        if filename.endswith(".txt"):
            with open(filename, "r") as f:
                content = f.read()
                obj = eval(content)
                to_yaml[filename.removesuffix('.txt')] = obj
    with open("output.yaml", "w") as f:
        yaml.dump(to_yaml, f)

read_files()
