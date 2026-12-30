# SPDX-License-Identifier: CC0-1.0
"""Immutable fill evidence. Mutable operation state owns the append-only list, never a candidate.

`python candidate_audit.py <checkpoint-directory>` verifies and prints an archive outside
Blender, so this module imports nothing from its package.
"""
from collections.abc import Callable, Generator, Iterable, Mapping, Sequence
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import asdict, dataclass, field, fields, replace
from enum import Enum
from functools import partial
from gzip import compress, decompress
from hashlib import sha256
from json import dumps, loads
from math import inf, isclose, isfinite, log, sqrt
from pathlib import Path
from sys import argv
from types import MappingProxyType
from typing import Final, Protocol, TypeIs, override

type Point = tuple[float,float,float]
NAME = 'candidates.json.gz'

DENSITY_BAND=1.08
# The terms a fill's total adds up. 'continuity' is Simple Fill's preference among its own grids.
COSTS=('base','surface','density_cost','spread_cost','shallow','crossing','allowances','continuity')


@dataclass(frozen=True,slots=True)
class Weights:
    """What each fault of a fill costs, except its distance from the surface
    (`fill_score.surface_fit_weight`). `score_weights.ENTRIES` explains them; native
    `fill_score::Weights` has the same names and defaults."""
    bends: float = 1.
    stopped: float = .04
    stopped_first: float = .06
    stopped_share: float = .1
    winding: float = 4.
    poles: float = .22
    crossings: float = 1.
    shear: float = 1.
    stretch: float = 1.
    bad_faces: float = 1.
    typical_face: float = 2.
    worst_tenth: float = .5
    worst_twentieth: float = .35
    average_face: float = .1
    size_jumps: float = .5
    triangles: float = 2.
    density: float = 4.
    uneven: float = 1.
    shallow: float = 2.
    allowances: float = 1.


weights: ContextVar[Weights]=ContextVar('score_weights',default=Weights())


@dataclass(frozen=True,slots=True)
class Parameters:
    target: float
    weight: float
    density: float | None
    band: float = DENSITY_BAND
    density_scale: float = field(default_factory=lambda: weights.get().density)
    triangle_scale: float = field(default_factory=lambda: weights.get().triangles)
    stopped_fraction: float = field(default_factory=lambda: weights.get().stopped_share)
    stopped: float = field(default_factory=lambda: weights.get().stopped)
    stopped_root: float = field(default_factory=lambda: weights.get().stopped_first)
    pole: float = field(default_factory=lambda: weights.get().poles)
    helix: float = field(default_factory=lambda: weights.get().winding)
    bends: float = field(default_factory=lambda: weights.get().bends)
    uneven: float = field(default_factory=lambda: weights.get().uneven)


@dataclass(frozen=True,slots=True)
class Part:
    """One named value: a ranking key part, a score term or a decision term
    (native `candidate_audit::Part`)."""
    name: str
    value: float


type Terms = tuple[Part,...]


def terms(**values: float) -> Terms:
    """Named values in argument order."""
    return tuple(Part(name,float(value)) for name,value in values.items())


@dataclass(frozen=True,slots=True)
class Key:
    """A candidate's ranking key: named parts compared in order (native `candidate_audit::Key`).

    Only keys naming the same parts in the same order can be ordered; comparing others is a
    defect and raises.
    """
    parts: Terms

    @classmethod
    def of(cls, *parts: Part, **named: float) -> 'Key':
        """`parts`, then `named` in argument order."""
        return cls((*(Part(p.name,float(p.value)) for p in parts),*terms(**named)))

    def names(self) -> tuple[str,...]:
        return tuple(p.name for p in self.parts)

    def values(self) -> tuple[float,...]:
        return tuple(p.value for p in self.parts)

    def __contains__(self, name: object) -> bool:
        return any(name==p.name for p in self.parts)

    def part(self, name: str) -> float:
        """The value of the part `name`; a key without it is a defect."""
        for p in self.parts:
            if p.name==name:
                return p.value
        raise KeyError(f'Ranking key has no part {name!r}: {self}')

    def with_part(self, name: str, value: float) -> 'Key':
        return Key((*self.parts,Part(name,float(value))))

    def _comparable(self, other: 'Key') -> tuple[float,...]:
        """This key's values, once other names the same parts in the same order."""
        if self.names()!=other.names():
            raise ValueError(f'Comparing ranking keys with different parts: {self} and {other}')
        return self.values()

    def __lt__(self, other: 'Key') -> bool:
        return self._comparable(other)<other.values()

    def __le__(self, other: 'Key') -> bool:
        return self._comparable(other)<=other.values()

    def __gt__(self, other: 'Key') -> bool:
        return self._comparable(other)>other.values()

    def __ge__(self, other: 'Key') -> bool:
        return self._comparable(other)>=other.values()

    @override
    def __str__(self) -> str:
        return '('+', '.join(f'{p.name}={p.value:g}' for p in self.parts)+')'


def _saved(value: float) -> float | str:
    """A measurement as archived: an infinite one, such as an unmeasured surface gap, is `blocked`."""
    return 'blocked' if value==inf else float(value)


def _saved_terms(terms: Terms) -> dict[str,float | str]:
    return {p.name:_saved(p.value) for p in terms}


def _values(terms: Terms) -> dict[str,float]:
    return {p.name:float(p.value) for p in terms}


@dataclass(frozen=True,slots=True)
class Score:
    parameters: Parameters
    terms: Terms
    key: Key

    def values(self) -> dict[str,float]:
        return _values(self.terms)

    def check(self) -> None:
        p = self.parameters
        terms = self.values()
        if (len(terms)!=len(self.terms) or not self.key.parts
                or len(set(self.key.names()))!=len(self.key.parts)
                or any(k!=inf and not isfinite(k) for k in self.key.values())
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
            base=(p.bends*terms['path']+p.stopped_fraction*stops/max(1.,terms['considered'])
                  +p.stopped*stops+p.stopped_root*sqrt(stops)+p.pole*terms['poles']
                  +p.helix*terms['helical']+terms['cells']
                  +p.triangle_scale*sqrt(max(0.,terms.get('triangles',0.)-terms.get('expected',0.))))
            same('base',base)
        if 'relative' in terms and 'deviation' in terms:
            same('base',abs(log(terms['relative']))+log(terms['deviation']))
        if 'area_ratio' in terms:
            if ('below_minimum' in self.key and self.key.part('below_minimum')
                    !=float(terms['area_ratio']<terms['minimum_ratio'])):
                raise ValueError('Inconsistent material density range')
        if 'faces' in terms and 'miss' in terms:
            same('miss',0. if p.density is None else max(0.,abs(log(terms['faces']/p.density))-log(p.band)))
            same('spread_cost',0. if p.density is None else p.uneven*terms['spread'])
        if 'density_cost' in terms:
            same('density_cost',p.density_scale*terms['miss']/log(p.band))
        if 'total' in terms:
            same('total',sum(terms.get(k,0.) for k in COSTS))
            # Joined layouts compare the cost as a float32, so rounding cannot decide between them.
            if 'total' not in self.key or not isclose(self.key.part('total'),terms['total'],rel_tol=1e-6):
                raise ValueError('Comparison did not use the recorded cost')


# Compared and hashed by identity: equal measurements are still separate decisions.
class Ground(Enum):
    """What a generator lays its connectivity out on. Each is a surface in 3D; a flat map is not
    allowed."""
    PATCH = "the patch's surface in even triangles"
    BAND = "rows between two borders, straight or along the band's surface"
    SECTORS = "a guide cut from the band's surface"
    UNKNOWN = 'not recorded'


# What each generator that starts a fill works on. A generator missing here shows as UNKNOWN,
# which `fill_origin_checks.recorded_surfaces` refuses.
GENERATED_ON: Final = MappingProxyType({
    **dict.fromkeys(('surface grid','regular grid','surface rows','adaptive rows','inset spokes','first inset',
                     'inset rows','inset placement','material sections','material contours','minimum partition',
                     'stepped core'),Ground.PATCH),
    **dict.fromkeys(('band placement','band strip'),Ground.BAND),
    'band sector fit':Ground.SECTORS})


@dataclass(frozen=True,slots=True,eq=False)
class Candidate:
    """A compared fill. `surfaces` tells on what its connectivity was generated."""
    number: int
    stage: str
    parents: tuple["Candidate",...]
    boundary: int
    points: tuple[Point,...]
    faces: tuple[tuple[int,...],...]
    labels: tuple[int,...]
    score: Score

    @property
    def surfaces(self) -> frozenset[Ground]:
        """What the generators behind this fill laid it out on: those of its first ancestors."""
        found: set[Ground] = set()
        seen: set[int] = set()
        pending: list[Candidate] = [self]
        while pending:
            item = pending.pop()
            if item.number not in seen:
                seen.add(item.number)
                pending.extend(item.parents)
                if not item.parents:
                    found.add(GENERATED_ON.get(item.stage,Ground.UNKNOWN))
        return frozenset(found)

    def check(self) -> None:
        if any(not 0<p.number<self.number for p in self.parents):
            raise ValueError(f'Invalid candidate parent at {self.number}')
        if (not 0<=self.boundary<=len(self.points) or any(v<0 or v>=len(self.points)
                                                        for face in self.faces for v in face)):
            raise ValueError(f'Invalid geometry at {self.number}')
        if self.labels and len(self.labels)!=len(self.faces):
            raise ValueError(f'Material count mismatch at {self.number}')
        if self.stage=='surface rows':
            terms=self.score.values()
            required={'base','surface','gap','total','path','raw_gap','width','faces','shallow','spread'}
            if (not required.issubset(terms)
                    or self.score.key.names()!=('folded','excess','outside_interval','total')
                    or self.score.key.part('total')!=terms['total']):
                raise ValueError(f'Invalid surface row comparison at {self.number}')
        try:
            self.score.check()
            terms=self.score.values()
            key=self.score.key
            if self.stage in ('surface grid','grid partition','grid turn redistribution'):
                distance=max(0.,terms['lower']-terms['faces'],terms['faces']-terms['upper']) if 'lower' in terms else 0.
                if ((key.part('outside_interval'),key.part('total'),key.part('density_miss'))
                        !=(distance,terms['total'],terms['miss'])):
                    raise ValueError(f'Invalid grid comparison at {self.number}')
            if self.stage=='simple grid' and (key.names()!=('total','start','width')
                                              or key.part('total')!=terms['total']):
                raise ValueError(f'Invalid simple grid comparison at {self.number}')
        except (KeyError,IndexError,OverflowError,ValueError) as error:
            raise ValueError(f'Invalid score at {self.number} {self.stage}: {error}') from error
        for parent in self.parents:
            p=parent.score.parameters
            current=self.score.parameters
            requested=self.score.values().get('requested_target',current.target)
            previous=parent.score.values().get('requested_target',p.target)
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


@dataclass(frozen=True,slots=True)
class Entries:
    """Comma-separated JSON objects for an archive's lists (native `candidate_archive::Earlier`)."""
    candidates: str
    decisions: str


@dataclass(frozen=True,slots=True)
class Decision:
    """A recorded decision: the stage that made it, its named terms and, for a refusal, each
    reason with how many trials gave it."""
    stage: str
    terms: Terms
    refusals: Terms = ()


class Journal:
    def __init__(self) -> None:
        self.rows: list[Candidate] = []
        self.imported: dict[Candidate,Candidate] = {}
        self.restored: bool=False
        self.decisions: list[Decision] = []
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

    def items(self) -> 'Entries':
        """The recorded rows and decisions as comma-separated JSON objects."""
        def text(value: object) -> str:
            return dumps(value,allow_nan=False,ensure_ascii=False,separators=(',',':'))
        return Entries(','.join(text(dict(id=c.number,stage=c.stage,parents=[p.number for p in c.parents],
                    boundary=c.boundary,points=c.points,faces=c.faces,labels=c.labels,score=dict(
                    parameters=asdict(c.score.parameters),terms=_saved_terms(c.score.terms),
                    key=[[p.name,_saved(p.value)] for p in c.score.key.parts]))) for c in self.rows),
                ','.join(text(dict(stage=d.stage,values=_saved_terms(d.terms))
                              |(dict(refusals=_saved_terms(d.refusals)) if d.refusals else {})) for d in self.decisions))

    def close(self, engine: Recorder | None = None) -> Archive:
        """Encode the run, release its geometry and refuse further rows."""
        if self.saved is not None:
            return self.saved
        try:
            try:
                entries=self.items()
            except BaseException:
                if engine is not None:
                    engine.discard_candidates()
                raise
            if engine is not None:
                self.saved=engine.finish_candidates(entries.candidates,entries.decisions,len(self.rows))
            else:
                text=('{"version":3,"backend":"Python","candidates":['+entries.candidates+'],"decisions":['+entries.decisions+']}')
                self.saved=Encoded(compress(text.encode(),compresslevel=1,mtime=0))
        finally:
            self.rows.clear()
            self.imported.clear()
            self.decisions.clear()
        return self.saved


requested_target: ContextVar[float | None] = ContextVar('requested_target',default=None)
probe: ContextVar[float | None] = ContextVar('probe',default=None)


def decision(stage: str,/,**values: float) -> None:
    if (journal:=active.get()) is not None:
        journal.decisions.append(Decision(stage,terms(**values)))


def refusal(stage: str,reasons: Mapping[str,int],/,**values: float) -> None:
    """Record work that produced no candidate, which would otherwise leave no trace."""
    if (journal:=active.get()) is not None:
        journal.decisions.append(Decision(stage,terms(**values),
                                          tuple(Part(reason,float(count)) for reason,count in reasons.items())))


active: ContextVar[Journal | None] = ContextVar('candidate_journal',default=None)
latest: Archive | None = None


def restore(previous: Journal | None) -> None:
    """A cache hit has no new comparison. Publish the original evidence if still available."""
    journal=active.get()
    if journal is not None and journal is not previous:
        journal.restored=True
        journal.saved=None if previous is None else previous.saved


def assess(stage: str, boundary: int, points: Sequence[Sequence[float]], faces: Sequence[Sequence[int]],
           parameters: Parameters, terms: Iterable[Part],
           key: Key, parents: Iterable[Candidate | None] = (), labels: Sequence[int] = ()) -> Candidate:
    journal=active.get() or Journal()
    if (requested:=requested_target.get()) is not None and requested!=parameters.target:
        terms=(*terms,Part('requested_target',requested))
    if (target:=probe.get()) is not None:
        terms=(*terms,Part('probe',target))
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
    decisions: tuple[Decision,...]

    def check(self) -> int:
        """Check every recorded cost and parent, and count the candidates."""
        for c in self.candidates:
            c.check()
        return len(self.candidates)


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


def _measured(value: object) -> float:
    return inf if value=='blocked' else _number(value)


def _text(value: object) -> str:
    if not isinstance(value,str):
        raise ValueError(f'Candidate archive needs text, not {value!r}')
    return value


def _terms(value: object) -> Terms:
    return tuple(Part(name,_measured(v)) for name,v in _object(value).items())


def _score(value: object) -> Score:
    data=_object(value,('parameters','terms','key'))
    # Archives from before the weights could be changed record neither of these, both 1.
    saved=_object({'bends':1.,'uneven':1.,**_object(data['parameters'])},tuple(f.name for f in fields(Parameters)))
    density=saved.pop('density')
    parameters=Parameters(density=None if density is None else _number(density),
                          **{name:_number(value) for name,value in saved.items()})
    if any(_number(value)<0. for value in saved.values()):
        raise ValueError(f'Unexpected scoring parameters {saved}')
    return Score(parameters,_terms(data['terms']),Key(tuple(map(_part,_list(data['key'])))))


def _part(value: object) -> Part:
    match _list(value):
        case [name,number]:
            return Part(_text(name),_measured(number))
        case _:
            raise ValueError(f'Candidate archive needs a named key part, not {value!r}')


def _run(value: object) -> Run:
    data=_object(value)
    version=_integer(data.get('version'))
    if version!=3 or data.get('backend') not in ('Python','Rust'):
        # Versions 1 and 2 recorded unnamed ranking keys, which cannot be checked by name.
        raise ValueError(f'Unknown candidate audit format {version}')
    _=_object(data,('version','backend','candidates','decisions'))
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
    decisions: list[Decision]=[]
    for saved in _list(data['decisions']):
        row=_object(saved)
        _=_object(saved,('stage','values','refusals') if 'refusals' in row else ('stage','values'))
        decisions.append(Decision(_text(row['stage']),_terms(row['values']),_terms(row.get('refusals',{}))))
    return Run(_text(data['backend']),tuple(restored.rows),tuple(decisions))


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
            print(c.number,c.stage,len(c.faces),'faces',c.score.key,'from',[p.number for p in c.parents],
                  'laid out on',sorted(ground.value for ground in c.surfaces))
        for d in saved.decisions:
            print(d.stage,_values(d.terms),_values(d.refusals))


if __name__=='__main__':
    main(argv[1:])
