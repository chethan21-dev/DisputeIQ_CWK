import sys, os
sys.path.insert(0, os.path.abspath(os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))))
import data_gen, agents
from train_models import train

def test_end_to_end(tmp_path):
    csv=tmp_path/'transactions.csv'; n=data_gen.generate(str(csv)); assert n>500
    agents.load_data(str(csv))
    metrics=train(str(csv),str(tmp_path/'artifacts'))
    import joblib
    ml=joblib.load(tmp_path/'artifacts'/'fraud_rf.joblib'); aml=joblib.load(tmp_path/'artifacts'/'aml_isolation_forest.joblib')
    agents.register_models(ml['model'],ml['features'],aml['model'],None)
    cases=[
      ("I was charged twice for withdrawing £200 at the ATM on 2026-10-14. Account ACC1001.","Approve refund"),
      ("I don't recognise an online transfer of £4800 on 2026-10-16. I think my account was hacked! Urgent. ACC1003.","Escalate to fraud team"),
      ("Please investigate a debit of £300 at the ATM on 2026-10-18. Account ACC1006.","Request more information"),
    ]
    for text,_ in cases:
        result=agents.run_pipeline(text)
        assert result['suggested'] in agents.OUTCOMES
        assert set(['a1','a2','a3','a4','a5','a6','a7','system']).issubset(result)
        assert result['system']['human_approval_required'] is True
    assert metrics['n_rows']==n
