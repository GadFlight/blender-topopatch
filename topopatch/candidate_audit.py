# SPDX-License-Identifier: CC0-1.0
"""Immutable fill evidence. Mutable operation state owns the append-only list, never a candidate.

`python candidate_audit.py <checkpoint-directory>` verifies and prints an archive outside
Blender, so this module imports nothing from its package.
"""
from collections.abc import Callable, Generator, Iterable, Sequence
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import asdict, dataclass, fields, replace
from functools import partial
from gzip import compress, decompress
from hashlib import sha256
from json import dumps, loads
from math import inf, isclose, isfinite, log, sqrt
from pathlib import Path
from sys import argv
from typing import Protocol, TypeIs

type Point = tuple[float,float,float]
type Terms = tuple[tuple[str,float],...]
NAME = 'candidates.json.gz'
type Key = tuple[float,...]

DENSITY_BAND=1.08
DENSITY_SCALE=2.
TRIANGLE_SCALE=2.
STOP_FRACTION=.1
STOP=.04
STOP_ROOT=.06
POLE=.22


@dataclass(frozen=True,slots=True)
class Parameters:
    target: float
    weight: float
    density: float | None
    band: float = DENSITY_BAND
    density_scale: float = DENSITY_SCALE
    triangle_scale: float = TRIANGLE_SCALE
    stopped_fraction: float = STOP_FRACTION
    stopped: float = STOP
    stopped_root: float = STOP_ROOT
    pole: float = POLE


@dataclass(frozen=True,slots=True)
class Score:
    parameters: Parameters
    terms: Terms
    key: Key

    def values(self) -> dict[str,float]:
        return {name:float(value) for name,value in self.terms}

    def check(self) -> None:
        p = self.parameters
        terms = dict(self.terms)
        if (len(terms)!=len(self.terms) or not self.key
                or any(k!=inf and not isfinite(k) for k in self.key)
                or not all(map(isfinite,(*terms.values(),p.target,p.weight)))
                or p.target<=0 or p.weight<0 or p.density is not None and not isfinite(p.density)):
            raise ValueError(f'Invalid score or parameters {self!r}')
        def same(name: str, expected: float) -> None:
            if not isclose(terms[name],expected,abs_tol=1e-9,rel_tol=1e-9):
                raise ValueError(f'{name} mismatch ({terms[name]} versus {expected})')
        if 'surface' in terms:
            same('surface',p.weight*terms['gap'])
        if 'path' in terms:
            stops=terms['considered']-terms['exits']
            base=(terms['path']+p.stopped_fraction*stops/max(1.,terms['considered'])
                  +p.stopped*stops+p.stopped_root*sqrt(stops)+p.pole*terms['poles']+terms['cells']
                  +p.triangle_scale*sqrt(abs(terms.get('triangles',0.)-terms.get('expected',0.))))
            same('base',base)
        if 'relative' in terms and 'deviation' in terms:
            same('base',abs(log(terms['relative']))+log(terms['deviation']))
        if 'area_ratio' in terms:
            same('miss',max(0.,abs(log(terms['area_ratio']))-log(p.band)))
            same('extra',log(terms['area_deviation']))
            if 'minimum_ratio' in terms and self.key[1]!=float(terms['area_ratio']<terms['minimum_ratio']):
                raise ValueError('Inconsistent material density range')
        if 'density_cost' in terms:
            same('density_cost',p.density_scale*terms['miss']/log(p.band))
        if 'total' in terms:
            same('total',sum(terms.get(k,0.) for k in ('base','surface','extra','density_cost','allowances')))
            if terms['total'] not in self.key:
                raise ValueError('Comparison did not use the recorded cost')


# Compared and hashed by identity: equal measurements are still separate decisions.
@dataclass(frozen=True,slots=True,eq=False)
class Candidate:
    number: int
    stage: str
    parents: tuple["Candidate",...]
    boundary: int
    points: tuple[Point,...]
    faces: tuple[tuple[int,...],...]
    labels: tuple[int,...]
    score: Score

    def check(self) -> None:
        if any(not 0<p.number<self.number for p in self.parents):
            raise ValueError(f'Invalid candidate parent at {self.number}')
        if (not 0<=self.boundary<=len(self.points) or any(v<0 or v>=len(self.points)
                                                        for face in self.faces for v in face)):
            raise ValueError(f'Invalid geometry at {self.number}')
        if self.labels and len(self.labels)!=len(self.faces):
            raise ValueError(f'Material count mismatch at {self.number}')
        if self.stage=='surface rows':
            terms=dict(self.score.terms)
            required={'base','surface','gap','extra','total','path','raw_gap','width','area_band','area_miss'}
            if (not required.issubset(terms) or len(self.score.key)!=4
                    or self.score.key[2:]!=(terms['total'],terms['area_miss'])):
                raise ValueError(f'Invalid surface row comparison at {self.number}')
        try:
            self.score.check()
            terms=self.score.values()
            key=self.score.key
            if self.stage in ('surface grid','grid partition','grid turn redistribution'):
                distance=0.
                if terms.keys() & {'lower','upper','ratio'}:
                    ratio=terms['ratio']
                    distance=max(0.,terms['lower']-ratio,ratio-terms['upper'])
                if key!=(distance,terms['total'],terms['miss']):
                    raise ValueError(f'Invalid grid comparison at {self.number}')
            if self.stage=='simple grid' and (len(key)!=3 or key[0]!=terms['total']):
                raise ValueError(f'Invalid simple grid comparison at {self.number}')
        except (KeyError,IndexError,OverflowError) as error:
            raise ValueError(f'Invalid score at {self.number}') from error
        for parent in self.parents:
            p=parent.score.parameters
            current=self.score.parameters
            requested=dict(self.score.terms).get('requested_target',current.target)
            previous=dict(parent.score.terms).get('requested_target',p.target)
            if p.weight!=current.weight or previous!=requested:
                raise ValueError(f'Surface fit changed between {parent.number} {parent.stage} {p} and {self.number} {self.stage} {current}')


class Archive(Protocol):
    """A finished run's compressed JSON. The Rust helper writes it on its own thread."""
    def data(self) -> bytes: ...
    def stored_bytes(self) -> int: ...


@dataclass(frozen=True,slots=True)
class Encoded:
    content: bytes

    def data(self) -> bytes:
        return self.content

    def stored_bytes(self) -> int:
        return len(self.content)


class Recorder(Protocol):
    """The Rust helper's recording functions."""
    def start_candidates(self) -> None: ...
    def discard_candidates(self) -> None: ...
    def finish_candidates(self,first: str,first_decisions: str,offset: int) -> Archive: ...


class Journal:
    def __init__(self) -> None:
        self.rows: list[Candidate] = []
        self.imported: dict[Candidate,Candidate] = {}
        self.restored: bool=False
        self.decisions: list[tuple[str,Terms]] = []
        self.saved: Archive | None = None

    def include(self, parent: Candidate) -> Candidate:
        if 0<parent.number<=len(self.rows) and self.rows[parent.number-1] is parent:
            return parent
        if parent in self.imported:
            return self.imported[parent]
        parents=tuple(map(self.include,parent.parents))
        local=replace(parent,number=len(self.rows)+1,parents=parents)
        self.rows.append(local)
        self.imported[parent]=local
        return local

    def links(self, numbers: Iterable[int]) -> tuple[Candidate,...]:
        links: list[Candidate]=[]
        for n in numbers:
            if not 0<n<=len(self.rows):
                raise ValueError(f'Missing candidate parent {n}')
            links.append(self.rows[n-1])
        return tuple(links)

    def add(self, stage: str, parents: tuple[Candidate,...], boundary: int, points: Sequence[Sequence[float]],
            faces: Sequence[Sequence[int]], labels: Sequence[int], score: Score) -> Candidate:
        if self.saved is not None:
            raise RuntimeError('Candidate journal already closed')
        links=tuple(map(self.include,parents))
        item = Candidate(len(self.rows)+1,stage,links,boundary,tuple((float(x),float(y),float(z))
            for x,y,z in points),tuple(tuple(map(int,f)) for f in faces),tuple(map(int,labels)),score)
        self.rows.append(item)
        return item

    def items(self) -> tuple[str,str]:
        """The recorded rows and decisions as comma-separated JSON objects."""
        def text(value: object) -> str:
            return dumps(value,allow_nan=False,separators=(',',':'))
        return (','.join(text(dict(id=c.number,stage=c.stage,parents=[p.number for p in c.parents],
                    boundary=c.boundary,points=c.points,faces=c.faces,labels=c.labels,score=dict(
                    parameters=asdict(c.score.parameters),terms=c.score.values(),
                    key=['blocked' if k==inf else float(k) for k in c.score.key]))) for c in self.rows),
                ','.join(text(dict(stage=stage,values={name:float(value) for name,value in values})) for stage,values in self.decisions))

    def close(self, engine: Recorder | None = None) -> Archive:
        """Encode the run, release its geometry and refuse further rows."""
        if self.saved is not None:
            return self.saved
        try:
            try:
                rows,decisions=self.items()
            except BaseException:
                if engine is not None:
                    engine.discard_candidates()
                raise
            if engine is not None:
                self.saved=engine.finish_candidates(rows,decisions,len(self.rows))
            else:
                text=('{"version":2,"backend":"Python","candidates":['+rows+'],"decisions":['+decisions+']}')
                self.saved=Encoded(compress(text.encode(),compresslevel=1,mtime=0))
        finally:
            self.rows.clear()
            self.imported.clear()
            self.decisions.clear()
        return self.saved


requested_target: ContextVar[float | None] = ContextVar('requested_target',default=None)
probe: ContextVar[float | None] = ContextVar('probe',default=None)


def decision(stage: str,**terms: float) -> None:
    if (journal:=active.get()) is not None:
        journal.decisions.append((stage,tuple(terms.items())))


active: ContextVar[Journal | None] = ContextVar('candidate_journal',default=None)
latest: Archive | None = None


def restore(previous: Journal | None) -> None:
    """A cache hit has no new comparison. Publish the original evidence if still available."""
    journal=active.get()
    if journal is not None and journal is not previous:
        journal.restored=True
        journal.saved=None if previous is None else previous.saved


def assess(stage: str, boundary: int, points: Sequence[Sequence[float]], faces: Sequence[Sequence[int]],
           parameters: Parameters, terms: Iterable[tuple[str,float]],
           key: Key, parents: Iterable[Candidate | None] = (), labels: Sequence[int] = ()) -> Candidate:
    journal=active.get() or Journal()
    if (requested:=requested_target.get()) is not None and requested!=parameters.target:
        terms=(*terms,("requested_target",requested))
    if (target:=probe.get()) is not None:
        terms=(*terms,("probe",target))
    return journal.add(stage,tuple(p for p in parents if p is not None),boundary,
                       points,faces,labels,Score(parameters,tuple(terms),key))


def write(directory: Path, data: bytes) -> None:
    _ = (directory/NAME).write_bytes(data)
    _ = (directory/(NAME+'.sha256')).write_text(sha256(data).hexdigest(),encoding='ascii')


def save(directory: Path, archive: Archive, warn: Callable[[str],None]) -> None:
    """Write optional evidence beside a capture, which stays usable if this fails."""
    try:
        write(directory,archive.data())
    except (OSError,RuntimeError) as error:
        warn(f'Could not save candidate evidence: {type(error).__name__}: {error}')


@contextmanager
def recording(engine: Recorder | None, directory: str, warn: Callable[[str],None]) -> Generator[None]:
    """Record one operation's candidates and leave the finished archive in `latest`.

    `engine` is the Rust helper when it runs the operation. The archive is written to
    `directory` before returning, unless that is empty.
    """
    global latest
    if active.get() is not None:
        yield
        return
    journal=Journal()
    if engine is not None:
        engine.start_candidates()
    token=active.set(journal)
    try:
        yield
    finally:
        active.reset(token)
        latest=None
        try:
            if journal.restored:
                if engine is not None:
                    engine.discard_candidates()
                latest=journal.saved
            else:
                latest=journal.close(engine)
            if directory and latest is not None:
                save(Path(directory),latest,warn)
        except Exception as error:
            warn(f'Could not save candidate evidence: {type(error).__name__}: {error}')


@dataclass(frozen=True,slots=True)
class Run:
    backend: str
    candidates: tuple[Candidate,...]
    decisions: tuple[tuple[str,Terms],...]
    reused: tuple['Run',...]

    def check(self) -> int:
        """Check every recorded cost and parent, and count the candidates."""
        for c in self.candidates:
            c.check()
        return len(self.candidates)+sum(run.check() for run in self.reused)


def _unique(pairs: list[tuple[str,object]]) -> dict[str,object]:
    result=dict(pairs)
    if len(result)!=len(pairs):
        raise ValueError('Duplicate candidate archive field')
    return result


_read_json: Callable[[bytes],object]=partial(loads,object_pairs_hook=_unique)


def _is_object(value: object) -> TypeIs[dict[str,object]]:
    return isinstance(value,dict)


def _is_list(value: object) -> TypeIs[list[object]]:
    return isinstance(value,list)


def _object(value: object, names: tuple[str,...] | None = None) -> dict[str,object]:
    if not _is_object(value) or names is not None and set(value)!=set(names):
        raise ValueError(f'Candidate archive needs an object with {names or "named numbers"}')
    return value


def _list(value: object) -> list[object]:
    if not _is_list(value):
        raise ValueError('Candidate archive needs a list')
    return value


def _integer(value: object) -> int:
    if not isinstance(value,int) or isinstance(value,bool):
        raise ValueError(f'Candidate archive needs an integer, not {value!r}')
    return value


def _number(value: object) -> float:
    if not isinstance(value,(int,float)) or isinstance(value,bool):
        raise ValueError(f'Candidate archive needs a number, not {value!r}')
    try:
        number=float(value)
    except OverflowError as error:
        raise ValueError('Candidate archive number out of range') from error
    if not isfinite(number):
        raise ValueError('Candidate archive needs a finite number')
    return number


def _text(value: object) -> str:
    if not isinstance(value,str):
        raise ValueError(f'Candidate archive needs text, not {value!r}')
    return value


def _terms(value: object) -> Terms:
    return tuple((name,_number(v)) for name,v in _object(value).items())


def _score(value: object) -> Score:
    data=_object(value,('parameters','terms','key'))
    saved=_object(data['parameters'],tuple(f.name for f in fields(Parameters)))
    density=saved['density']
    parameters=Parameters(_number(saved['target']),_number(saved['weight']),
                          None if density is None else _number(density))
    if {k:None if v is None else _number(v) for k,v in saved.items()}!=asdict(parameters):
        raise ValueError(f'Unexpected scoring parameters {saved}')
    return Score(parameters,_terms(data['terms']),
                 tuple(inf if k=='blocked' else _number(k) for k in _list(data['key'])))


def _run(value: object) -> Run:
    data=_object(value)
    version=_integer(data.get('version'))
    if version not in (1,2) or data.get('backend') not in ('Python','Rust'):
        raise ValueError('Unknown candidate audit format')
    names=('version','backend','candidates','decisions')
    _=_object(data,(*names,'reused') if version==1 else names)
    restored=Journal()
    for i,saved in enumerate(_list(data['candidates']),1):
        row=_object(saved,('id','stage','parents','boundary','points','faces','labels','score'))
        if _integer(row['id'])!=i:
            raise ValueError(f'Invalid candidate record {i}')
        points=[[_number(x) for x in _list(p)] for p in _list(row['points'])]
        if any(len(p)!=3 for p in points):
            raise ValueError(f'Invalid coordinates at {i}')
        _=restored.add(_text(row['stage']),restored.links(map(_integer,_list(row['parents']))),
                       _integer(row['boundary']),points,
                       [[_integer(v) for v in _list(face)] for face in _list(row['faces'])],
                       [_integer(v) for v in _list(row['labels'])],_score(row['score']))
    decisions: list[tuple[str,Terms]]=[]
    for saved in _list(data['decisions']):
        row=_object(saved,('stage','values'))
        decisions.append((_text(row['stage']),_terms(row['values'])))
    return Run(_text(data['backend']),tuple(restored.rows),tuple(decisions),
               tuple(map(_run,_list(data['reused']))) if version==1 else ())


def decode(data: bytes) -> Run:
    """Parse an archive, rebuild its parent links and check every recorded cost."""
    try:
        run=_run(_read_json(decompress(data)))
        _=run.check()
    except RecursionError as error:
        raise ValueError('Candidate archive nesting exceeds the reader limit') from error
    return run


def read(directory: Path) -> Run:
    data=(directory/NAME).read_bytes()
    if sha256(data).hexdigest()!=(directory/(NAME+'.sha256')).read_text(encoding='ascii'):
        raise ValueError('Candidate archive checksum mismatch')
    return decode(data)


def main(directories: Sequence[str]) -> None:
    for directory in directories:
        saved=read(Path(directory))
        print(directory,saved.backend,len(saved.candidates),'candidates')
        for c in saved.candidates:
            print(c.number,c.stage,len(c.faces),'faces',c.score.key,'from',[p.number for p in c.parents])
        for stage,values in saved.decisions:
            print(stage,dict(values))


if __name__=='__main__':
    main(argv[1:])
