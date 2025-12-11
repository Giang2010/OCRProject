def character_accuracy(pred, gt):
    matches = sum(1 for p, g in zip(pred, gt) if p == g)
    return matches / max(len(gt), 1)

def cer(pred, gt):
    import editdistance
    return editdistance.eval(pred, gt) / max(len(gt), 1)

def word_accuracy(pred, gt):
    p_words = pred.split()
    g_words = gt.split()

    matches = sum(1 for p, g in zip(p_words, g_words) if p == g)
    return matches / max(len(g_words), 1)
