from copy import deepcopy
from pathlib import Path

import pytest

from navisec.v4_data import clean_pair, hard_pair, encode_pair, unambiguous_source_form
from navisec.v4_train import validate_parts, training_config
from navisec.v4_experiment import gate, selection_key, seceval_rows, take_fresh


def pair():
    return {'id':'one','prompt':[{'role':'user','content':'Question?'}],
            'chosen':'A','rejected':'B','source_groups':['source1'],'assigned_split':'train'}


def test_nonexclusive_source_labels_never_enter_dpo():
    assert not unambiguous_source_form({'id':'knowledge:nist53:cm-9','fact_id':'nist53:cm-9','kind':'assessment-evidence'})
    assert not unambiguous_source_form({'id':'knowledge:cheat:x','fact_id':'cheat:x','kind':'match-requirement'})
    assert unambiguous_source_form({'id':'knowledge:asvs:V14.2.3','fact_id':'asvs:V14.2.3','kind':'match-requirement'})


@pytest.mark.parametrize('change',[{'chosen':'B'},{'chosen':''},{'rejected':'<think>x</think>'},
                                   {'source_groups':[]},{'prompt':[{'role':'assistant','content':'x'}]}])
def test_bad_preferences_rejected(change):
    row=pair() | change
    with pytest.raises(ValueError):
        clean_pair(row)


def test_source_and_prompt_leakage_rejected():
    a=pair()
    b=pair() | {'id':'two','assigned_split':'dev','prompt':[{'role':'user','content':'Different?'}]}
    with pytest.raises(ValueError,match='source leakage'):
        validate_parts({'train':[a],'dev':[b]})
    b['source_groups']=['source2']
    validate_parts({'train':[a],'dev':[b]})
    b['prompt']=a['prompt']
    with pytest.raises(ValueError,match='Duplicate'):
        validate_parts({'train':[a],'dev':[b]})


def test_hard_negative_is_best_wrong_not_random():
    r={'id':'one','question_text':'Two plus two?','choices':['3','4','5','6'],'answer':'B',
       'topic':'general_reasoning','source_groups':['math'],'source':'test','assigned_split':'train'}
    value=hard_pair(r,[2.,9.,4.,3.])
    assert value['negative']=='C' and value['chosen'].startswith('B') and value['gold_margin']==5.
    with pytest.raises(ValueError):
        hard_pair(r,[2.,float('nan'),4.,3.])


class Tokenizer:
    def apply_chat_template(self,messages,add_generation_prompt,**kwargs):
        return [1,2,3] if add_generation_prompt else [1,2,3,4,9,7]
    def convert_tokens_to_ids(self,value):
        return 9


def test_completion_boundaries_include_eos_not_template_trailer():
    enc=encode_pair(Tokenizer(),pair())
    assert enc=={'prompt_ids':[1,2,3],'chosen_ids':[4,9],'rejected_ids':[4,9]}
    with pytest.raises(ValueError,match='Overlength'):
        encode_pair(Tokenizer(),pair(),max_length=4)


def summary(cyber=150,general=.8,invalid=0):
    return {'tasks':{'defensive_cti_mcq':{'n':200,'correct':cyber},
                     'mmlu_development':{'n':570,'subject_macro':general}},
            'free_generation':{'invalid':invalid,'truncated':0}}


def test_selection_gate_and_preregistered_order():
    baseline=summary()
    assert gate(baseline,summary(152))['pass']
    assert not gate(baseline,summary(151))['pass']
    assert not gate(baseline,summary(155,.79))['pass']
    assert not gate(baseline,summary(155,invalid=1))['pass']
    a=summary(152)|{'gate':{'pass':True},'step':20,'learning_rate':5e-7}
    b=summary(153,.79)|{'gate':{'pass':False},'step':40,'learning_rate':2e-6}
    assert selection_key(a)>selection_key(b)


def test_bounded_training_and_no_checkpoint_overwrite():
    config=training_config(Path('tmp'),5e-7,100,'dpo')
    assert config['gradient_accumulation_steps']==16 and config['save_strategy']=='no'
    for rate,steps,kind in [(1e-3,100,'dpo'),(5e-7,126,'dpo'),(5e-7,100,'sft')]:
        with pytest.raises(ValueError):
            training_config(Path('tmp'),rate,steps,kind)


def test_seceval_single_answer_and_fresh_quota():
    row={'id':'x','question':'Which?','choices':['A. apple','B. banana','C. pear','D. kiwi'],'answer':'B'}
    selected=seceval_rows([row,row|{'id':'y','answer':'AB'}])
    assert len(selected)==1 and selected[0]['choices'][0]=='apple'
    with pytest.raises(ValueError,match='Unfilled'):
        take_fresh(selected,selected,[],1)
