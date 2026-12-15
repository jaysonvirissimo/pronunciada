from pronunciada import Scorer, report

audio = "en-learner-1.mp3"
text = "It was a beautiful day for a float"

scorer = Scorer("en")
result = scorer.score(audio, text)
print(report.render(result, color=True))
