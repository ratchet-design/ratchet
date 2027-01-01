// *MESH BINARY, FILE=<mesh.fsmesh>: the C3D10 mesh and node / element sets of a deck from a FSMESH01 file.
//
// FSMESH01 (little-endian, tightly packed, no padding anywhere):
//   header (40 bytes, struct "<8sIIQQII"):
//     char magic[8] = "FSMESH01"; uint32 version = 1; uint32 flags (0, or any of the compact bits below);
//     uint64 n_nodes; uint64 n_elems; uint32 n_nsets; uint32 n_elsets
//   int64  node_ids[n_nodes]            deck node ids (> 0)
//   double xyz[3 * n_nodes]             x, y, z per node (finite)
//   int64  elem_ids[n_elems]            deck element ids (> 0)
//   int64  conn[10 * n_elems]           10 deck node ids per C3D10 element, ccx node order (> 0)
//   n_nsets records, then n_elsets records, each:
//     uint32 name_len (> 0); uint64 count; char name[name_len]; int64 ids[count] (> 0)
//   nothing after the last record.
// Compact flag bits (am/deck_gen.py write_fsmesh(compact=True) writes 7):
//   1: no node_ids / elem_ids arrays; ids are 1..n_nodes and 1..n_elems
//   2: conn as int32 (10 * n_elems * 4 bytes)
//   4: set ids as int32 (count * 4 bytes)
// Nodes, elements and set members are appended to what the deck already holds, as further *NODE, *ELEMENT,
// *NSET and *ELSET cards would; set names are case-insensitive (stored upper case).
#pragma once

#include <string>

namespace fs {

struct Deck;

void read_mesh_bin(const std::string &path, Deck &D, const std::string &where);

} // namespace fs
