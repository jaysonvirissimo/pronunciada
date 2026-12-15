from pronunciada import Scorer

scorer = Scorer("en")
audio = "en-learner-1.mp3"
text = "It was a beautiful day for a float"

result = scorer.score(audio, text)
word = min(result.words, key=lambda w: w.prob)

print(f"Audio      {audio}")
print(f"Sentence   {text}")
print(f"Word       {word.text}   {word.prob:.0%}")
print()
sounds = [f"/{phone.ipa}/" for phone in word.phones]
scores = [f"{phone.prob:.0%}" for phone in word.phones]
print("Sound      " + "".join(s.ljust(9) for s in sounds).rstrip())
print("Score      " + "".join(s.ljust(9) for s in scores).rstrip())
