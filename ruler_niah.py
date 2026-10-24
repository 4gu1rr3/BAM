"""RULER NIAH (Hsieh et al., COLM 2024): os 8 needle-in-a-haystack do RULER.

E o subconjunto que o paper do BAM (Bianchessi et al., ICLR 2026, Table 4)
usa nos modelos de 120M. O codigo do Arthur que gerou
/scratch/malta01/l12/ruler_results_0050.json nao esta disponivel; este
script reimplementa a geracao a partir do RULER oficial
(github.com/hsiehjackson/RULER: scripts/data/synthetic/niah.py,
scripts/synthetic.yaml, scripts/data/synthetic/constants.py e
scripts/eval/synthetic/constants.py) e grava o resultado no MESMO formato
JSON do Arthur ("sequence lengths" + uma chave por tarefa, comprimento ->
acuracia), para as tabelas saírem do mesmo jeito.

Estrutura espelhada do passkey_short.py: carrega o modelo pelo
Evaluator.load_model, faz forward unico (sem KV-cache -- o forward_chunk
saiu em 02/09/2026), sweep crescente de comprimentos com OOM tratado como
teto do modelo, seed por comprimento, e imprime o JSON final entre
RULER_RESULT_START/END. Alem disso guarda em <log_dir>/results.json (chave
'ruler', com a configuracao na chave como o PasskeyEvaluator faz) e em
<log_dir>/ruler_results.json (formato do Arthur).

O que e IGUAL ao RULER oficial
  - templates, frase da agulha ("One of the special magic {type_needle_v}
    for {key} is: {value}."), answer prefix, troca 'Some'->'A' /
    'are'->'is' quando ha um valor so, haystacks (noise, essay = ensaios
    do Paul Graham baixados pelo download_paulgraham_essay.py oficial,
    needle), profundidades (40 pontos de 0 a 100%), busca binaria do
    tamanho do haystack com tokens_to_generate=128 reservados no
    orcamento, chaves adj-noun do wonderwords, numeros de 7 digitos,
    UUIDs v4, e a metrica string_match_all.
  - Prompt = input + answer_prefix, exatamente como o call_api.py do
    RULER monta para o template 'base' (sem chat template).

Desvios (documentados tambem no relatorio)
  1. Tokenizer: o do treino (Mistral-7B-Instruct-v0.3), sem BOS -- igual
     ao passkey. O RULER com HF poria BOS; --bos liga.
  2. sent_tokenize: nltk/wonderwords nao estao no venv (e nao instalamos
     nada nele). A segmentacao em frases do ensaio foi pre-computada UMA
     vez com nltk 3.10.4/punkt_tab sobre o texto inteiro
     (data/ruler/essay_sentences.json, spans de caracteres). Para um
     prefixo de N palavras usam-se as frases inteiras do prefixo mais a
     frase final truncada. Difere do sent_tokenize do texto truncado no
     maximo na ultima frase (validado no CPU).
  3. Palavras-chave: o RULER sorteia de sorted(set(adj-noun)) (6,2M
     strings); aqui sorteia-se adj e noun independentes das mesmas listas
     (data/ruler/words.json). Mesma distribuicao a menos de colisoes de
     string, que nao mudam nada na tarefa.
  4. Geracao: greedy, mas com limite de tokens novos menor que os 128 do
     RULER (que continuam reservados no orcamento do prompt). Por padrao
     (--max_new 0) o limite e ceil(1.5*len(resposta)) + 8 tokens, onde
     resposta = ": v1, v2, ...". A geracao para tambem quando todas as
     referencias ja apareceram no texto (string_match_all e monotona no
     prefixo, entao isso e exato) ou no EOS. --max_new 128 reproduz o
     limite oficial, ao custo de ~3x mais forwards nas amostras que erram.
  5. n amostras: o RULER usa 500 por tarefa; o JSON do Arthur tem
     granularidade 1/50 (1/200 no multiquery = 50 x 4 consultas), entao o
     default aqui e 50.
  6. Amostra que estoura o orcamento perde 10 palavras / 1 frase de
     haystack por vez, nao 500 / 25 como no RULER (--official_decrement
     volta ao oficial). Ver generate_samples: em 1024 o passo oficial
     deixava ~1/3 dos prompts de essay com ~230 tokens.
  7. Seeds: random.Random(f'{seed}|{tarefa}|{seq_len}') isolado por
     (tarefa, comprimento), nao o random_seed=42 global do RULER.
"""

import argparse
import bisect
import fcntl
import inspect
import json
import math
import os
import random
import re
import sys
import uuid
from contextlib import nullcontext
from time import time

import torch

RULER_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'data', 'ruler')

# scripts/synthetic.yaml do RULER, so as tarefas niah_*.
TASKS = {
    'niah_single_1':   dict(type_haystack='noise',  type_needle_k='words', type_needle_v='numbers', num_needle_k=1, num_needle_v=1, num_needle_q=1),
    'niah_single_2':   dict(type_haystack='essay',  type_needle_k='words', type_needle_v='numbers', num_needle_k=1, num_needle_v=1, num_needle_q=1),
    'niah_single_3':   dict(type_haystack='essay',  type_needle_k='words', type_needle_v='uuids',   num_needle_k=1, num_needle_v=1, num_needle_q=1),
    'niah_multikey_1': dict(type_haystack='essay',  type_needle_k='words', type_needle_v='numbers', num_needle_k=4, num_needle_v=1, num_needle_q=1),
    'niah_multikey_2': dict(type_haystack='needle', type_needle_k='words', type_needle_v='numbers', num_needle_k=1, num_needle_v=1, num_needle_q=1),
    'niah_multikey_3': dict(type_haystack='needle', type_needle_k='uuids', type_needle_v='uuids',   num_needle_k=1, num_needle_v=1, num_needle_q=1),
    'niah_multivalue': dict(type_haystack='essay',  type_needle_k='words', type_needle_v='numbers', num_needle_k=1, num_needle_v=4, num_needle_q=1),
    'niah_multiquery': dict(type_haystack='essay',  type_needle_k='words', type_needle_v='numbers', num_needle_k=1, num_needle_v=1, num_needle_q=4),
}

# scripts/data/synthetic/constants.py do RULER, TASKS['niah'].
TOKENS_TO_GENERATE = 128
TEMPLATE = ("Some special magic {type_needle_v} are hidden within the following text. "
            "Make sure to memorize it. I will quiz you about the {type_needle_v} afterwards.\n"
            "{context}\nWhat are all the special magic {type_needle_v} for {query} mentioned in the provided text?")
ANSWER_PREFIX = " The special magic {type_needle_v} for {query} mentioned in the provided text are"

# scripts/data/synthetic/niah.py do RULER.
NEEDLE = "One of the special magic {type_needle_v} for {key} is: {value}."
NOISE = "The grass is green. The sky is blue. The sun is yellow. Here we go. There and back again."
DEPTHS = [int(round(x)) for x in torch.linspace(0, 100, 40).double().tolist()]


def string_match_all(preds, refs):
    """Copia literal de scripts/eval/synthetic/constants.py do RULER (0..100)."""
    score = sum([sum([1.0 if r.lower() in pred.lower() else 0.0 for r in ref]) / len(ref) for pred, ref in zip(preds, refs)]) / len(preds) * 100
    return round(score, 2)


def postprocess_pred(predict_str):
    """scripts/eval/evaluate.py do RULER: caracteres de controle viram '\\n'."""
    return re.sub(r'[\x00-\x1f]', '\n', predict_str).strip()


def _found_all(text, refs):
    t = text.lower()
    return all(r.lower() in t for r in refs)


class _Essay:
    """Haystack 'essay': palavras dos ensaios do Paul Graham + frases pre-segmentadas.

    O RULER faz sent_tokenize(" ".join(haystack[:N])) a cada amostra. Sem
    nltk no venv, usamos os spans de frase do texto inteiro (computados uma
    vez com o proprio nltk) e cortamos no caractere onde termina a N-esima
    palavra. Frases que terminam antes do corte saem identicas; a ultima
    sai truncada no corte.
    """
    def __init__(self, ruler_dir=RULER_DIR):
        with open(os.path.join(ruler_dir, 'PaulGrahamEssays.json')) as f:
            essay = json.load(f)['text']
        self.words = re.sub(r'\s+', " ", essay).split(" ")
        self.text = " ".join(self.words).strip()
        with open(os.path.join(ruler_dir, 'essay_sentences.json')) as f:
            self.spans = [tuple(s) for s in json.load(f)['spans']]
        assert self.spans[-1][1] <= len(self.text), 'essay_sentences.json nao bate com o ensaio'
        self.ends = [b for _, b in self.spans]
        # cum[k] = len(" ".join(words[:k])) + 1. As palavras nao tem espaco e a
        # primeira nao e vazia, entao esse prefixo e prefixo de self.text.
        self.cum = [0]
        for w in self.words:
            self.cum.append(self.cum[-1] + len(w) + 1)

    def _prefix_sents(self, n):
        if n <= 0:
            return []
        cut = min(self.cum[n] - 1, len(self.text))
        k = bisect.bisect_right(self.ends, cut)
        sents = [self.text[a:b] for a, b in self.spans[:k]]
        if k < len(self.spans):
            tail = self.text[self.spans[k][0]:cut].strip()
            if tail:
                sents.append(tail)
        return sents

    def sentences(self, num_haystack):
        # Acima do tamanho do ensaio o RULER repete o haystack; aproximamos
        # repetindo a lista de frases (nunca acontece ate 32k tokens: o
        # ensaio tem ~525k palavras).
        n_words = len(self.words)
        reps, rem = divmod(num_haystack, n_words)
        sents = []
        if reps:
            sents = self._prefix_sents(n_words) * reps
        return sents + self._prefix_sents(rem)


class RulerNIAHGenerator:
    """Gera as amostras de uma tarefa NIAH seguindo o niah.py do RULER."""

    def __init__(self, tokenizer='mistralai/Mistral-7B-Instruct-v0.3', ruler_dir=RULER_DIR,
                 tokens_to_generate=TOKENS_TO_GENERATE, bos=False, shuffle_seed=42):
        from transformers import AutoTokenizer
        self.tokenizer = AutoTokenizer.from_pretrained(tokenizer) if isinstance(tokenizer, str) else tokenizer
        self.tokens_to_generate = tokens_to_generate
        self.bos = bos
        self.shuffle_seed = shuffle_seed
        self.essay = _Essay(ruler_dir)
        with open(os.path.join(ruler_dir, 'words.json')) as f:
            w = json.load(f)
        self.adjs, self.nouns = w['adjs'], w['nouns']

    def encode(self, text):
        ids = self.tokenizer(text, add_special_tokens=False)['input_ids']
        return ([self.tokenizer.bos_token_id] + ids) if self.bos else ids

    # ---- sorteios (generate_random_* do niah.py) ----
    def _random(self, rng, type_needle):
        if type_needle == 'numbers':
            return str(rng.randint(10**6, 10**7 - 1))
        if type_needle == 'words':
            return f"{rng.choice(self.adjs)}-{rng.choice(self.nouns)}"
        if type_needle == 'uuids':
            return str(uuid.UUID(int=rng.getrandbits(128), version=4))
        raise NotImplementedError(type_needle)

    def generate_input_output(self, cfg, rng, num_haystack):
        """generate_input_output do niah.py, com rng explicito no lugar do random global."""
        num_needle_k = max(cfg['num_needle_k'], cfg['num_needle_q'])
        keys, values, needles = [], [], []
        for _ in range(num_needle_k):
            keys.append(self._random(rng, cfg['type_needle_k']))
            value = []
            for _ in range(cfg['num_needle_v']):
                value.append(self._random(rng, cfg['type_needle_v']))
                needles.append(NEEDLE.format(type_needle_v=cfg['type_needle_v'], key=keys[-1], value=value[-1]))
            values.append(value)

        # O RULER embaralha com um Random novo de seed fixa a cada chamada.
        random.Random(self.shuffle_seed).shuffle(needles)

        if cfg['type_haystack'] == 'essay':
            document_sents = self.essay.sentences(num_haystack)
            insertion_positions = [0] + \
                sorted([int(len(document_sents) * (depth / 100)) for depth in rng.sample(DEPTHS, len(needles))]) + \
                [len(document_sents)]
            document_sents_list = []
            for i in range(1, len(insertion_positions)):
                last_pos, next_pos = insertion_positions[i-1], insertion_positions[i]
                document_sents_list.append(" ".join(document_sents[last_pos:next_pos]))
                if i-1 < len(needles):
                    document_sents_list.append(needles[i-1])
            context = " ".join(document_sents_list)
        else:
            if cfg['type_haystack'] == 'noise':
                sentences = [NOISE] * num_haystack
            else:  # 'needle': distratores com o mesmo formato da agulha
                sentences = [NEEDLE.format(type_needle_v=cfg['type_needle_v'],
                                           key=self._random(rng, cfg['type_needle_k']),
                                           value=self._random(rng, cfg['type_needle_v']))
                             for _ in range(num_haystack)]
            indexes = sorted(rng.sample(range(num_haystack), len(needles)), reverse=True)
            for index, element in zip(indexes, needles):
                sentences.insert(index, element)
            context = "\n".join(sentences)

        indices = rng.sample(range(num_needle_k), cfg['num_needle_q'])
        queries = [keys[i] for i in indices]
        answers = [a for i in indices for a in values[i]]
        query = ', '.join(queries[:-1]) + ', and ' + queries[-1] if len(queries) > 1 else queries[0]

        # prepare.py concatena template + answer_prefix ANTES das trocas de
        # singular, entao o answer prefix tambem vira "... is".
        template = TEMPLATE + ANSWER_PREFIX
        type_needle_v = cfg['type_needle_v']
        if cfg['num_needle_q'] * cfg['num_needle_v'] == 1:
            template = template.replace('Some', 'A')
            template = template.replace('are all', 'is')
            template = template.replace('are', 'is')
            template = template.replace('answers', 'answer')
            type_needle_v = type_needle_v[:-1]
        # Prompt = input + answer_prefix, como o call_api.py do RULER envia.
        input_text = template.format(type_needle_v=type_needle_v, context=context, query=query)
        return input_text, answers

    def generate_samples(self, task, max_seq_length, num_samples, rng, fine_decrement=True):
        """generate_samples do niah.py: busca binaria do haystack e amostras <= orcamento.

        fine_decrement: no RULER, a amostra que estoura o orcamento (chaves e
        valores sorteados tem numero de tokens variavel) perde `incremental`
        unidades de haystack de uma vez -- 500 palavras no essay, ~650
        tokens. Em 4k-128k isso e ruido; em 1024 derruba o prompt para ~230
        tokens, abaixo do contexto de treino (512), e infla a acuracia. Com
        fine_decrement=True o passo e incremental//50 (10 palavras no essay,
        1 frase no noise/needle) e toda amostra fica logo abaixo do orcamento.
        False = comportamento oficial.
        """
        cfg = TASKS[task]
        ttg = self.tokens_to_generate
        if cfg['type_haystack'] == 'essay':
            incremental = 500
        else:
            incremental = 25
        if cfg['type_haystack'] != 'essay' and max_seq_length < 4096:
            incremental = 5

        sample_input_text, _ = self.generate_input_output(cfg, rng, incremental)
        tokens_per_haystack = len(self.encode(sample_input_text)) / incremental
        estimated_max_questions = int((max_seq_length / tokens_per_haystack) * 3)
        lower_bound, upper_bound = incremental, max(estimated_max_questions, incremental * 2)
        optimal_num_haystack = None
        while lower_bound <= upper_bound:
            mid = (lower_bound + upper_bound) // 2
            input_text, _ = self.generate_input_output(cfg, rng, mid)
            if len(self.encode(input_text)) + ttg <= max_seq_length:
                optimal_num_haystack = mid
                lower_bound = mid + 1
            else:
                upper_bound = mid - 1
        num_haystack = optimal_num_haystack if optimal_num_haystack is not None else incremental

        samples = []
        for _ in range(num_samples):
            used_haystack = num_haystack
            while True:
                input_text, answers = self.generate_input_output(cfg, rng, used_haystack)
                ids = self.encode(input_text)
                if len(ids) + ttg <= max_seq_length:
                    break
                step = max(1, incremental // 50) if fine_decrement else incremental
                if used_haystack <= step:
                    raise ValueError(f'{task}: nem {used_haystack} de haystack cabe em {max_seq_length}')
                used_haystack -= step
            samples.append({'input_ids': ids, 'answers': answers, 'text': input_text,
                            'num_haystack': used_haystack})
        return samples


def _draft_and_cap(gen, sample, max_new):
    """Rascunho (resposta canonica) para o decode especulativo e o limite de tokens novos.

    O rascunho so acelera: com greedy, cada token aceito e conferido contra o
    argmax do proprio modelo, entao a saida e identica a do greedy token a
    token. A atencao e causal, entao tokens a frente da posicao lida nao
    influenciam o logit dela (validado em CPU para todas as classes).
    """
    ids = sample['input_ids']
    # Os modelos copiam o formato da agulha ("... is: 1234567."), entao a
    # primeira coisa que geram e ':' (visto no BAM SSMax em CPU).
    answer = ": " + ", ".join(sample['answers']) + "."
    full = gen.encode(sample['text'] + answer)
    draft = full[len(ids):] if full[:len(ids)] == ids else gen.encode(answer)[1 if gen.bos else 0:]
    cap = max_new if max_new > 0 else min(gen.tokens_to_generate, math.ceil(1.5 * len(draft)) + 8)
    return draft[:cap], min(cap, gen.tokens_to_generate)


def _supports_hidden(model):
    base = getattr(model, '_orig_mod', model)
    return 'return_hidden' in inspect.signature(base.forward).parameters


@torch.inference_mode()
def greedy_generate(model, gen, samples, seq_len, device, batch_size=1, max_new=0,
                    use_hidden=True, verbose=True, tag=''):
    """Greedy de varios tokens sem KV-cache, com forward unico de comprimento fixo.

    Cada linha do batch e um buffer [seq_len] = prompt + tokens gerados +
    chute (rascunho/Jacobi) + enchimento. Como o modelo e causal, o logit na
    posicao p so depende de tokens <= p, entao o enchimento a direita nao
    muda nada -- e o shape fica FIXO em [batch, seq_len], o que com
    torch.compile(dynamic=False) significa um compile por comprimento,
    exatamente como no passkey.

    A cada forward le-se o argmax nas posicoes P-1+len(gerado)+j e aceita-se
    a maior cadeia consistente com o chute (decode especulativo greedy /
    Jacobi): no minimo 1 token por forward, a saida e a do greedy.

    As linhas que terminam recebem a proxima amostra da fila (batch
    continuo), mantendo o shape.
    """
    eos = gen.tokenizer.eos_token_id
    pad = eos
    B = max(1, min(batch_size, len(samples)))
    buf = torch.full((B, seq_len), pad, dtype=torch.long)
    rows = [None] * B
    queue = list(range(len(samples)))
    preds = [None] * len(samples)
    n_forward = 0
    done = 0
    score_sum = 0.0
    start = time()

    def load(r):
        if not queue:
            rows[r] = None
            return
        i = queue.pop(0)
        s = samples[i]
        draft, cap = _draft_and_cap(gen, s, max_new)
        P = len(s['input_ids'])
        assert P + cap <= seq_len, f'prompt {P} + {cap} > {seq_len}'
        buf[r, :P] = torch.tensor(s['input_ids'])
        rows[r] = {'i': i, 'P': P, 'cap': cap, 'gen': [], 'guess': list(draft)}
        buf[r, P:P+len(draft)] = torch.tensor(draft, dtype=torch.long)

    for r in range(B):
        load(r)

    while any(rows):
        W = max(len(st['guess']) + 1 for st in rows if st)
        idx = torch.zeros(B, W, dtype=torch.long)
        for r, st in enumerate(rows):
            if st:
                base = st['P'] - 1 + len(st['gen'])
                idx[r] = torch.clamp(torch.arange(base, base + W), max=seq_len - 1)
        x = buf.to(device)
        idx_d = idx.to(device)
        if use_hidden:
            # Mesmo caminho do passkey com --logits_chunk: so projeta as
            # posicoes lidas, em vez de [B, T, 32768] logits em fp32.
            h = model(x, return_hidden=True)
            hs = torch.gather(h, 1, idx_d.unsqueeze(-1).expand(-1, -1, h.shape[-1]))
            y = model.output(hs).float().argmax(-1).cpu()
            del h, hs
        else:
            logits = model(x)
            y = torch.gather(logits, 1, idx_d.unsqueeze(-1).expand(-1, -1, logits.shape[-1])).argmax(-1).cpu()
            del logits
        n_forward += 1

        for r, st in enumerate(rows):
            if not st:
                continue
            yr = y[r].tolist()
            g = st['guess']
            new = [yr[0]]
            k = 0
            while k < len(g) and g[k] == yr[k] and k + 1 < len(yr):
                new.append(yr[k+1])
                k += 1
            room = st['cap'] - len(st['gen'])
            new = new[:room]
            stop = False
            if eos in new:
                new = new[:new.index(eos)]
                stop = True
            st['gen'] += new
            text = postprocess_pred(gen.tokenizer.decode(st['gen'], skip_special_tokens=True))
            refs = samples[st['i']]['answers']
            # string_match_all e monotona no prefixo da saida: achadas todas
            # as referencias, gerar mais nao muda a nota.
            if stop or len(st['gen']) >= st['cap'] or _found_all(text, refs):
                preds[st['i']] = text
                done += 1
                score_sum += sum(rr.lower() in text.lower() for rr in refs) / len(refs)
                load(r)
                continue
            # Proximo chute = o que o modelo previu depois do ultimo token aceito.
            st['guess'] = yr[k+1:][:st['cap'] - len(st['gen'])]
            P, ng = st['P'], len(st['gen'])
            buf[r, P:P+ng] = torch.tensor(st['gen'], dtype=torch.long)
            if st['guess']:
                buf[r, P+ng:P+ng+len(st['guess'])] = torch.tensor(st['guess'], dtype=torch.long)
        if verbose:
            print(f"                seq_len: {seq_len}, {tag}: {done}/{len(samples)} score {score_sum:.2f}/{done} "
                  f"fwd {n_forward} took {(time()-start)/n_forward:.2f}s/fwd", end='\r', flush=True)
    return preds, n_forward


# ---------------------------------------------------------------------------
# results.json / ruler_results.json
# ---------------------------------------------------------------------------

def result_config(sample_size, seed, max_new, tokens_to_generate, bos, official_decrement=False):
    # Mesma ideia do PasskeyEvaluator: tudo que muda o numero entra na chave,
    # senao reavaliar com outra config devolve o cache antigo em silencio.
    return str(('niah', sample_size, seed, max_new, tokens_to_generate, bos, official_decrement))


def _locked_update(log_dir, fn):
    """Le-modifica-grava results.json sob flock.

    As duas GPUs rodam processos separados sobre o MESMO log_dir; sem trava
    um sobrescreveria o que o outro acabou de gravar.
    """
    path = os.path.join(log_dir, 'results.json')
    with open(os.path.join(log_dir, '.results.lock'), 'a+') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        try:
            results = {'passkey': None, 'perplexity': None}
            if os.path.exists(path):
                with open(path) as f:
                    results = json.load(f)
            out = fn(results)
            if out is not None:
                tmp = path + f'.tmp{os.getpid()}'
                with open(tmp, 'w') as f:
                    json.dump(results, f, indent=4)
                os.replace(tmp, path)
            return results
        finally:
            fcntl.flock(lock, fcntl.LOCK_UN)


def arthur_format(entry):
    """Formato de ruler_results_0050.json: "sequence lengths" + tarefas em ordem alfabetica."""
    lens = sorted({int(L) for t in TASKS for L in entry.get(t, {})})
    out = {'sequence lengths': lens}
    for t in sorted(TASKS):
        out[t] = {str(L): entry[t][str(L)] for L in lens if str(L) in entry.get(t, {})}
    return out


def _is_oom(exc):
    # Igual ao passkey_short: sob torch.compile o OOM vem embrulhado.
    chain, e = [], exc
    while e is not None and e not in chain:
        chain.append(e); e = e.__cause__ or e.__context__
    return any(isinstance(e, torch.cuda.OutOfMemoryError)
               or 'out of memory' in str(e).lower() for e in chain)


def main():
    from eval_utils import Evaluator

    parser = argparse.ArgumentParser()
    parser.add_argument('--log_dir', type=str, required=True)
    parser.add_argument('--device', type=str, default='cuda:0')
    parser.add_argument('--dtype', type=str, default='bfloat16')
    parser.add_argument('--lengths', type=int, nargs='+',
                        default=[1024, 1536, 2048, 3072, 4096, 6144, 8192, 10240, 12288])
    parser.add_argument('--tasks', type=str, nargs='+', default=list(TASKS), choices=list(TASKS))
    parser.add_argument('--sample_size', type=int, default=50)
    parser.add_argument('--seed', type=int, default=1337)
    parser.add_argument('--max_new', type=int, default=0,
                        help='limite de tokens gerados. 0 = auto (1.5x resposta + 8); 128 = RULER oficial')
    parser.add_argument('--tokens_to_generate', type=int, default=TOKENS_TO_GENERATE,
                        help='tokens reservados no orcamento do prompt (RULER: 128)')
    parser.add_argument('--batch_size', type=int, default=1,
                        help='amostras por forward. Em OOM cai pela metade antes de desistir')
    parser.add_argument('--official_decrement', action='store_true',
                        help='amostra que estoura perde 500 palavras/25 frases de haystack, como no '
                             'RULER (ver generate_samples). Default: passo fino')
    parser.add_argument('--bos', action=argparse.BooleanOptionalAction, default=False,
                        help='prefixa BOS (o passkey nao usa)')
    parser.add_argument('--compile', action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument('--attn_chunk', type=int, default=0,
                        help='CoPE/DAPE: ver passkey_short.py')
    parser.add_argument('--attn_ref_len', type=int, default=0,
                        help='CoPE/DAPE: ver passkey_short.py')
    parser.add_argument('--out_json', type=str, default='ruler_results.json',
                        help='arquivo no formato do Arthur, relativo ao log_dir')
    parser.add_argument('--no_cache', action='store_true',
                        help='ignora o que ja esta em results.json')
    args = parser.parse_args()

    # Mesma armadilha do passkey: load_model concatena sem separador.
    log_dir = args.log_dir if args.log_dir.endswith('/') else args.log_dir + '/'
    ptdtype = {'float32': torch.float32, 'bfloat16': torch.bfloat16, 'float16': torch.float16}[args.dtype]
    is_cuda = 'cuda' in args.device
    ctx = torch.autocast(device_type='cuda', dtype=ptdtype) if is_cuda else nullcontext()

    if args.compile:
        # Um compile por (comprimento, batch); ver passkey_short.py.
        # 'import torch._dynamo' aqui dentro tornaria 'torch' local a main().
        import torch._dynamo as dynamo
        dynamo.config.cache_size_limit = max(64, 8 * len(args.lengths))

    ev = Evaluator(device=args.device, compile=args.compile, dtype=args.dtype,
                   perplexity_dataset_dirs=[], passkey_samplings=[],
                   attn_chunk=args.attn_chunk, attn_ref_len=args.attn_ref_len)
    model = ev.load_model(log_dir)
    model.eval()
    use_hidden = _supports_hidden(model)
    model.to(args.device)
    if args.compile:
        # dynamic=False obrigatorio (CantSplit no flex_attention do RoPE).
        model = torch.compile(model, dynamic=False)

    gen = RulerNIAHGenerator(tokens_to_generate=args.tokens_to_generate, bos=args.bos)
    cfg_key = result_config(args.sample_size, args.seed, args.max_new, args.tokens_to_generate, args.bos,
                            args.official_decrement)

    print(f'=== RULER NIAH | {log_dir} | device {args.device} | compile={args.compile} | '
          f'seed={args.seed} | n={args.sample_size} | max_new={args.max_new or "auto"} | '
          f'batch={args.batch_size} | return_hidden={use_hidden} ===', flush=True)

    bs = args.batch_size
    stop_all = False
    for seq_len in sorted(args.lengths):
        for task in args.tasks:
            cached = _locked_update(log_dir, lambda r: None)
            entry = (cached.get('ruler') or {}).get(cfg_key, {})
            if not args.no_cache and str(seq_len) in entry.get(task, {}):
                print(f'CACHE seq_len={seq_len} task={task} acc={entry[task][str(seq_len)]*100:.1f}%', flush=True)
                continue
            # Seed por (tarefa, comprimento): rodar um subconjunto da grade,
            # ou dividir a grade entre GPUs, reproduz os mesmos prompts.
            rng = random.Random(f'{args.seed}|{task}|{seq_len}')
            samples = gen.generate_samples(task, seq_len, args.sample_size, rng,
                                           fine_decrement=not args.official_decrement)
            lens = [len(s['input_ids']) for s in samples]
            if is_cuda:
                torch.cuda.empty_cache()
                torch.cuda.reset_peak_memory_stats(args.device)
            t0 = time()
            while True:
                try:
                    with ctx:
                        preds, n_fwd = greedy_generate(model, gen, samples, seq_len, args.device,
                                                       batch_size=bs, max_new=args.max_new,
                                                       use_hidden=use_hidden, tag=task)
                    break
                except Exception as exc:
                    if not _is_oom(exc):
                        print(f'\nERRO seq_len={seq_len} task={task}: {type(exc).__name__}: {exc}', flush=True)
                        raise
                    if is_cuda:
                        torch.cuda.empty_cache()
                    if bs > 1:
                        bs //= 2
                        print(f'\nOOM seq_len={seq_len} task={task} -- batch cai para {bs}', flush=True)
                        continue
                    print(f'\nOOM seq_len={seq_len} task={task} -- teto deste modelo atingido, '
                          f'parando o sweep', flush=True)
                    stop_all = True
                    break
            if stop_all:
                break
            acc = string_match_all(preds, [s['answers'] for s in samples]) / 100
            peak = torch.cuda.max_memory_allocated(args.device) / 2**30 if is_cuda else 0.0
            dt = time() - t0
            print(f'\nRESULT seq_len={seq_len} task={task} acc={acc*100:.1f}% peak={peak:.2f}GiB '
                  f'prompt={min(lens)}-{max(lens)} fwd={n_fwd} took={dt:.0f}s', flush=True)
            print(f'  exemplo: refs={samples[0]["answers"]} pred={preds[0][:200]!r}', flush=True)

            def put(results, task=task, seq_len=seq_len, acc=acc, peak=peak, n_fwd=n_fwd, dt=dt):
                e = results.setdefault('ruler', None) or {}
                results['ruler'] = e
                c = e.setdefault(cfg_key, {})
                c.setdefault(task, {})[str(seq_len)] = acc
                c.setdefault('peak_GiB', {}).setdefault(task, {})[str(seq_len)] = round(peak, 2)
                c.setdefault('n_forward', {}).setdefault(task, {})[str(seq_len)] = n_fwd
                c.setdefault('seconds', {}).setdefault(task, {})[str(seq_len)] = round(dt, 1)
                # Ainda sob a trava: as duas GPUs escrevem o mesmo arquivo.
                with open(os.path.join(log_dir, args.out_json), 'w') as f:
                    json.dump(arthur_format(c), f, indent=4)
                return True
            # Grava a cada (tarefa, comprimento): um OOM/queda depois nao
            # joga fora o que ja rodou.
            _locked_update(log_dir, put)
        if stop_all:
            break

    results = _locked_update(log_dir, lambda r: None)
    final = arthur_format(((results.get('ruler') or {}).get(cfg_key)) or {})
    print('RULER_RESULT_START', flush=True)
    print(json.dumps({'log_dir': log_dir, 'sample_size': args.sample_size, 'seed': args.seed,
                      'max_new': args.max_new, 'compiled': args.compile, 'results': final}), flush=True)
    print('RULER_RESULT_END', flush=True)


if __name__ == '__main__':
    main()
