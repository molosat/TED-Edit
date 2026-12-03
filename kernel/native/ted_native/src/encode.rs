//! Serializes known TED node layouts under the GIL.
//! The Python writer handles unsupported inputs and reports their errors.

use pyo3::ffi;
use pyo3::prelude::*;
use pyo3::types::{PyBytes, PyInt, PyList, PyTuple, PyType};

use super::{
    CHUNK_HEADER_BYTES, MINI_HEADER_BYTES, Object, PYTHON_SUBTYPE_DEALLOC, SIZE_MASK, SlotType,
    TupleType, WORD_BYTES, read_subtype_dealloc,
};

const CONTAINER_BIT: u32 = !SIZE_MASK;
// Writable trees can be cyclic or deeper than the parser's grammar.
const MAX_CHUNK_DEPTH: usize = 64;

type Classes<'py> = (Bound<'py, PyType>, Bound<'py, PyType>);

#[derive(FromPyObject)]
struct EncodeClasses<'py> {
    chunk_node: Classes<'py>,
    chunk_body: Classes<'py>,
    mini_node: Classes<'py>,
    mini_body: Classes<'py>,
    raw_body: Classes<'py>,
    sealed_tuple: Bound<'py, PyType>,
}

struct SlotPair<'py, const COUNT: usize> {
    base: SlotType<'py, COUNT>,
    sealed: SlotType<'py, COUNT>,
}

impl<'py, const COUNT: usize> SlotPair<'py, COUNT> {
    fn read(
        (base, sealed): Classes<'py>,
        names: [&str; COUNT],
        dealloc: ffi::destructor,
    ) -> PyResult<Self> {
        Ok(Self {
            base: SlotType::read(base, names, dealloc)?,
            sealed: SlotType::read(sealed, names, dealloc)?,
        })
    }

    fn offsets_for(&self, object: &Object<'py>) -> Option<[usize; COUNT]> {
        let class: *mut ffi::PyTypeObject = object.get_type_ptr();
        if class == self.base.class.as_type_ptr() {
            Some(self.base.offsets)
        } else if class == self.sealed.class.as_type_ptr() {
            Some(self.sealed.offsets)
        } else {
            None
        }
    }
}

struct EncodeTypes<'py> {
    chunk_node: SlotPair<'py, 3>,
    chunk_body: SlotPair<'py, 1>,
    mini_node: SlotPair<'py, 2>,
    mini_body: SlotPair<'py, 1>,
    raw_body: SlotPair<'py, 1>,
    sealed_tuple: TupleType<'py>,
}

impl<'py> EncodeTypes<'py> {
    fn read(py: Python<'py>, classes: EncodeClasses<'py>) -> PyResult<Self> {
        let dealloc: ffi::destructor =
            *PYTHON_SUBTYPE_DEALLOC.get_or_try_init(py, || read_subtype_dealloc(py))?;
        Ok(Self {
            chunk_node: SlotPair::read(
                classes.chunk_node,
                ["type_id", "raw_size_word", "body"],
                dealloc,
            )?,
            chunk_body: SlotPair::read(classes.chunk_body, ["children"], dealloc)?,
            mini_node: SlotPair::read(classes.mini_node, ["mini_id", "payload"], dealloc)?,
            mini_body: SlotPair::read(classes.mini_body, ["minis"], dealloc)?,
            raw_body: SlotPair::read(classes.raw_body, ["payload"], dealloc)?,
            sealed_tuple: TupleType::read(classes.sealed_tuple, dealloc)?,
        })
    }

    fn sequence<'a>(&self, object: &'a Object<'py>) -> Option<Sequence<'a, 'py>> {
        if let Ok(list) = object.cast_exact::<PyList>() {
            return Some(Sequence::List(list));
        }
        if let Ok(tuple) = object.cast_exact::<PyTuple>() {
            return Some(Sequence::Tuple(tuple));
        }
        if object.get_type_ptr() == self.sealed_tuple.0.as_type_ptr() {
            return object.cast::<PyTuple>().ok().map(Sequence::Tuple);
        }
        None
    }
}

enum Sequence<'a, 'py> {
    List(&'a Bound<'py, PyList>),
    Tuple(&'a Bound<'py, PyTuple>),
}

impl<'py> Sequence<'_, 'py> {
    fn visit(&self, mut visit_item: impl FnMut(&Object<'py>) -> Option<()>) -> Option<()> {
        match self {
            Self::List(list) => {
                for index in 0..list.len() {
                    // SAFETY: the exact list owns each item. Traversal holds
                    // the GIL and calls no Python code that could mutate it.
                    let item: Borrowed<'_, 'py, PyAny> = unsafe {
                        Borrowed::from_ptr(
                            list.py(),
                            ffi::PyList_GET_ITEM(list.as_ptr(), index as isize),
                        )
                    };
                    visit_item(&item)?;
                }
            }
            Self::Tuple(tuple) => {
                for index in 0..tuple.len() {
                    // SAFETY: the layout was checked and the index is within
                    // this live, immutable tuple.
                    let item: Borrowed<'_, 'py, PyAny> =
                        unsafe { tuple.get_borrowed_item_unchecked(index) };
                    visit_item(&item)?;
                }
            }
        }
        Some(())
    }
}

fn read_slot<'a, 'py>(object: &'a Object<'py>, offset: usize) -> Option<&'a Object<'py>> {
    // SAFETY: the caller selected an offset validated for the exact class.
    // The live object owns its slot and the GIL holds it stable during the walk.
    unsafe {
        let slot: &*mut ffi::PyObject = &*object.as_ptr().cast::<u8>().add(offset).cast();
        if slot.is_null() {
            return None; // Python handles an uninitialized slot.
        }
        Some(Bound::ref_from_ptr(object.py(), slot))
    }
}

struct Writer<'a> {
    bytes: Option<&'a mut [u8]>,
    position: usize,
}

impl Writer<'_> {
    fn write_at(&mut self, start: usize, bytes: &[u8]) -> Option<()> {
        if let Some(output) = self.bytes.as_deref_mut() {
            output
                .get_mut(start..start + bytes.len())?
                .copy_from_slice(bytes);
        }
        Some(())
    }

    fn append(&mut self, bytes: &[u8]) -> Option<()> {
        let start: usize = self.position;
        self.position = start.checked_add(bytes.len())?;
        self.write_at(start, bytes)
    }
}

fn append_mini(writer: &mut Writer<'_>, types: &EncodeTypes<'_>, mini: &Object<'_>) -> Option<()> {
    let [id_slot, payload_slot]: [usize; 2] = types.mini_node.offsets_for(mini)?;
    let mini_id: u8 = read_slot(mini, id_slot)?
        .cast_exact::<PyInt>()
        .ok()?
        .extract()
        .ok()?;
    let payload: &Bound<'_, PyBytes> = read_slot(mini, payload_slot)?.cast_exact().ok()?;
    let bytes: &[u8] = payload.as_bytes();
    let payload_bytes: u8 = u8::try_from(bytes.len()).ok()?;
    let header: [u8; MINI_HEADER_BYTES] = [mini_id, payload_bytes];
    writer.append(&header)?;
    writer.append(bytes)
}

fn append_body<'py>(
    writer: &mut Writer<'_>,
    types: &EncodeTypes<'py>,
    body: &Object<'py>,
    depth: usize,
) -> Option<()> {
    if let Some([payload_slot]) = types.raw_body.offsets_for(body) {
        let payload: &Bound<'_, PyBytes> = read_slot(body, payload_slot)?.cast_exact().ok()?;
        let bytes: &[u8] = payload.as_bytes();
        // Check a raw leaf before even attempting to copy its payload.
        if bytes.len() > SIZE_MASK as usize {
            return None;
        }
        return writer.append(bytes);
    }
    if let Some([children_slot]) = types.chunk_body.offsets_for(body) {
        return types
            .sequence(read_slot(body, children_slot)?)?
            .visit(|child| append_chunk(writer, types, child, depth + 1));
    }
    let [minis_slot]: [usize; 1] = types.mini_body.offsets_for(body)?;
    types
        .sequence(read_slot(body, minis_slot)?)?
        .visit(|mini| append_mini(writer, types, mini))
}

fn append_chunk<'py>(
    writer: &mut Writer<'_>,
    types: &EncodeTypes<'py>,
    chunk: &Object<'py>,
    depth: usize,
) -> Option<()> {
    if depth >= MAX_CHUNK_DEPTH {
        return None;
    }
    let [id_slot, word_slot, body_slot]: [usize; 3] = types.chunk_node.offsets_for(chunk)?;
    let type_id: u32 = read_slot(chunk, id_slot)?
        .cast_exact::<PyInt>()
        .ok()?
        .extract()
        .ok()?;
    let raw_word: &Bound<'_, PyInt> = read_slot(chunk, word_slot)?.cast_exact().ok()?;
    // SAFETY: raw_word is an exact int, so masking cannot call Python or
    // overflow even when a writable node has a negative or oversized word.
    let flags: u32 =
        unsafe { ffi::PyLong_AsUnsignedLongMask(raw_word.as_ptr()) as u32 } & CONTAINER_BIT;
    let header_start: usize = writer.position;
    writer.append(&type_id.to_le_bytes())?;
    writer.append(&flags.to_le_bytes())?;
    append_body(writer, types, read_slot(chunk, body_slot)?, depth)?;
    let body_bytes: usize = writer.position - header_start - CHUNK_HEADER_BYTES;
    if body_bytes > SIZE_MASK as usize {
        return None;
    }
    let size_word: u32 = flags | body_bytes as u32;
    writer.write_at(header_start + WORD_BYTES, &size_word.to_le_bytes())
}

#[pyfunction]
pub(super) fn encode_roots<'py>(
    roots: &Object<'py>,
    tail: &Object<'py>,
    classes: &Object<'py>,
) -> PyResult<Option<Bound<'py, PyBytes>>> {
    let py: Python<'py> = roots.py();
    // Stale layouts and unfamiliar tree values belong to the Python writer.
    let layouts: PyResult<EncodeTypes<'py>> = classes
        .extract()
        .and_then(|classes| EncodeTypes::read(py, classes));
    let Ok(types) = layouts else {
        return Ok(None);
    };
    let (Some(roots), Ok(tail)) = (types.sequence(roots), tail.cast_exact::<PyBytes>()) else {
        return Ok(None);
    };
    let write = |writer: &mut Writer<'_>| -> Option<()> {
        roots.visit(|root| append_chunk(writer, &types, root, 0))?;
        writer.append(tail.as_bytes())
    };

    // Validate sizes before allocating the final bytes, including the root tail.
    let mut measure: Writer<'_> = Writer {
        bytes: None,
        position: 0,
    };
    if write(&mut measure).is_none() || measure.position > isize::MAX as usize {
        return Ok(None);
    }
    let mut complete: bool = false;
    let bytes: Bound<'py, PyBytes> = PyBytes::new_with(py, measure.position, |bytes| {
        let mut writer: Writer<'_> = Writer {
            bytes: Some(bytes),
            position: 0,
        };
        complete = write(&mut writer).is_some() && writer.position == measure.position;
        Ok(())
    })?;
    Ok(complete.then_some(bytes))
}
