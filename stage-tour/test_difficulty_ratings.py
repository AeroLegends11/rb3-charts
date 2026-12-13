import tempfile,unittest
from pathlib import Path
from difficulty_ratings import calculate,source_rating

def packet(step,mask=1):
    return dict(duration=60,notes=[dict(seconds=i*step,mask=mask,sustains=[]) for i in range(int(60/step))])

class RatingsTests(unittest.TestCase):
    def test_faster_chord_chart_scores_higher_and_is_marked_estimate(self):
        slow=calculate(packet(1));fast=calculate(packet(.1,7))
        self.assertGreater(fast['tier'],slow['tier']);self.assertTrue(fast['estimated'])
        self.assertTrue(all(0<=v<=1 for v in fast['categories'].values()))

    def test_guitar_source_rating_and_skipped_note_label(self):
        with tempfile.TemporaryDirectory() as tmp:
            run=Path(tmp);(run/'original-song').mkdir();(run/'original-song/song.ini').write_text('[song]\ndiff_guitar=0\n')
            p=packet(.1,7);p.update(source_run=tmp,adaptation={'skipped_open_source_ids':['fixture']})
            rating=calculate(p);self.assertEqual(rating['tier'],1);self.assertFalse(rating['estimated']);self.assertIn('adapted',rating['label'])
            (run/'original-song/song.ini').write_text('[song]\ndiff_guitar=-1\n')
            self.assertTrue(calculate(p)['estimated'])

    def test_rock_band_uses_guitar_not_band_tier(self):
        with tempfile.TemporaryDirectory() as tmp:
            run=Path(tmp);(run/'onyx-project').mkdir();(run/'onyx-project/song.yml').write_text('metadata:\n  difficulty: {tier: 2}\nparts:\n  guitar:\n    grybo:\n      difficulty: {tier: 6}\n')
            self.assertEqual(source_rating(run),(6,'Rock Band guitar tier'))

if __name__=='__main__':unittest.main()
