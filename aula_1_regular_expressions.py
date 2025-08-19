import re
import string

### Exercise 2

text = """
Llamas are fascinating animals that are found in the Andes Mountains.
Yoda says that cute animals they are.
Are llamas cute? Yes they are!
A llama never leaves its herd and will protect it with its life.
They are known for their long necks and thick fur.
Llamas are used as pack animals by indigenous people because they are strong and can carry heavy loads.
They are also very social animals and are often seen in groups.
Llamas ARE herbivores, which means they are only eating plants.
They are also known for their gentle and calm nature, which makes them popular in petting zoos.
Overall, llamas are remarkable creatures that are a joy to observe and are important to the cultures where they are found.
"""


def find_words(word_to_find, text):
    text = text.upper()
    text = text.translate(str.maketrans("", "", string.punctuation))
    words = text.split()
    matching_words = []
    for w in words:
        if w == word_to_find.upper():
            matching_words.append(w)
    return len(matching_words)

word_to_find = "ARE"
count = find_words(word_to_find, text)
print(f'The word "are" appears {count} times in this text.')


### Exercise 3

texto = "llama llamas lamas"
words = texto.split()

print([re.match(r"llamas?", w).group() for w in words if re.match(r"llamas?", w)])


### Exercise 4

print(re.match(r"[aA][bB]c*", "BAbaaaccc"))