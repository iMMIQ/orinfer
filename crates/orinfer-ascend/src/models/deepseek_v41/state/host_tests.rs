use super::*;
use crate::backend::ascend::tests::Fixture;

#[test]
fn padded_draft_ring_restores_only_live_history_after_rejected_writes() {
    let mut fixture = Fixture::new();
    let session = fixture.session();
    let source = session.allocate(256 * 4).unwrap();
    let destination = session.allocate(256 * 4).unwrap();
    let buffers = BTreeMap::from([("swa".into(), source.clone())]);
    let restored = BTreeMap::from([("swa".into(), destination.clone())]);
    let layout = StateLayout {
        buffer: "swa".into(),
        row_bytes: 4,
        tokens_per_row: 1,
        window: Some(128),
        circular: true,
        append_only: false,
    };
    let mut pool = HostPool::default();
    for (id, start) in [127usize, 128, 255, 256, 257, 2047].into_iter().enumerate() {
        let mut bytes = vec![0; 256 * 4];
        for position in start.saturating_sub(256)..start + 6 {
            bytes[position % 256 * 4..position % 256 * 4 + 4]
                .copy_from_slice(&(position as u32).to_le_bytes());
        }
        session.upload(&source, 0, &bytes).unwrap().wait().unwrap();
        // Three accepted inputs; the last three writes remain outside history.
        let history = vec![1; start + 3];
        let saved = Snapshot::capture(
            &session,
            std::iter::once(&layout),
            &buffers,
            &history,
            id as u64 + 1,
            None,
        )
        .unwrap();
        let host = HostSnapshot::offload(&session, &saved, &mut pool).unwrap();
        session.fill(&destination, 7).unwrap().wait().unwrap();
        host.restore_host_into(&session, &restored).unwrap();
        let actual = session.download(&destination, 0, 256 * 4).unwrap();
        let spans = layout.spans(history.len(), 256 * 4).unwrap();
        for offset in 0..actual.len() {
            assert_eq!(
                actual[offset],
                if spans.iter().any(|s| s.contains(&offset)) {
                    bytes[offset]
                } else {
                    7
                }
            );
        }
    }
    drop((pool, buffers, restored, source, destination, session));
    fixture.assert_clean();
}
fn shared_page_lifecycle(session: &Session) {
    let grain = 2 << 20;
    let source = session.reserve(grain * 2).unwrap();
    session.grow_many(&[(source.clone(), 32)]).unwrap();
    session
        .upload(&source, 0, &[73; 32])
        .unwrap()
        .wait()
        .unwrap();
    let layout = StateLayout {
        buffer: "kv".into(),
        row_bytes: 1,
        tokens_per_row: 1,
        window: None,
        circular: false,
        append_only: true,
    };
    let buffers = BTreeMap::<String, _>::from([("kv".into(), source.clone())]);
    let before = session.allocated_bytes();
    let (allocation, range, offset) = session.publish_kv(&source, 17).unwrap().remove(0);
    let saved = Snapshot {
        history: vec![1; 17],
        pieces: vec![Piece {
            name: layout.buffer,
            offset: range.offset,
            bank_id: allocation.id,
            bank_bytes: allocation.bytes,
            buffer: DeviceBuffer {
                allocation,
                source: offset,
                bytes: range.bytes,
            },
        }],
    };
    assert_eq!(
        session.allocated_bytes(),
        before,
        "publication allocates no KV backing"
    );
    let original = saved.pieces[0].bank_id;
    let target = session.reserve(grain * 2).unwrap();
    let target_map = BTreeMap::from([("kv".into(), target.clone())]);
    let address = target.pointer();
    saved.restore_into(session, &target_map).unwrap();
    assert_eq!(
        session.allocated_bytes(),
        before,
        "restoration aliases the same physical KV"
    );
    assert_eq!(session.download(&target, 0, 17).unwrap(), [73; 17]);
    session.upload(&target, 17, &[91]).unwrap().wait().unwrap();
    assert_eq!(target.pointer(), address);
    assert_eq!(
        session.allocated_bytes(),
        before + grain,
        "tail writes allocate one private page"
    );
    assert_eq!(session.download(&source, 0, 32).unwrap(), [73; 32]);
    assert_eq!(session.download(&target, 17, 2).unwrap(), [91, 0]);
    let mut pool = HostPool::default();
    let host = HostSnapshot::offload(session, &saved, &mut pool).unwrap();
    assert_eq!(
        host.allocations()[&original],
        17,
        "CPU stores valid bytes, not physical padding"
    );
    drop((saved, buffers, source));
    assert_eq!(
        session.allocated_bytes(),
        grain,
        "CPU cache does not pin device backing"
    );
    let second = session.reserve(grain * 2).unwrap();
    let second_map = BTreeMap::from([("kv".into(), second.clone())]);
    host.restore_host_into(session, &second_map).unwrap();
    assert_eq!(session.allocated_bytes(), grain * 2);
    assert_eq!(second.kv_preview(17).unwrap()[0].0.id, original);
    assert_eq!(session.download(&second, 0, 17).unwrap(), [73; 17]);
    let third = session.reserve(grain * 2).unwrap();
    let third_map = BTreeMap::from([("kv".into(), third.clone())]);
    host.restore_host_into(session, &third_map).unwrap();
    assert_eq!(
        session.allocated_bytes(),
        grain * 2,
        "second CPU hit reuses resident backing"
    );
    session.upload(&second, 0, &[11]).unwrap().wait().unwrap();
    assert_eq!(session.download(&third, 0, 1).unwrap(), [73]);
    assert_eq!(session.download(&second, 0, 1).unwrap(), [11]);
    drop((
        host, pool, target_map, target, second_map, second, third_map, third,
    ));
    assert_eq!(
        session.allocated_bytes(),
        0,
        "all references release physical memory exactly once"
    );
}
fn compact_checkpoint_lifecycle(session: &Session) {
    let grain = 2 << 20;
    let source = session.reserve(grain * 2).unwrap();
    let ring = session.allocate(64).unwrap();
    let buffers = BTreeMap::from([
        ("kv".to_owned(), source.clone()),
        ("ring".to_owned(), ring.clone()),
    ]);
    let layouts = [
        StateLayout {
            buffer: "kv".into(),
            row_bytes: 1,
            tokens_per_row: 1,
            window: None,
            circular: false,
            append_only: true,
        },
        StateLayout {
            buffer: "ring".into(),
            row_bytes: 64,
            tokens_per_row: 0,
            window: None,
            circular: false,
            append_only: false,
        },
    ];
    let mut pool = HostPool::default();
    for (i, n) in [2048, 2049, grain + 17].into_iter().enumerate() {
        let value = 71 + i as u8;
        session.grow_many(&[(source.clone(), n + 1)]).unwrap();
        session
            .upload(&source, n - 17, &[value; 17])
            .unwrap()
            .wait()
            .unwrap();
        session.fill(&ring, value).unwrap().wait().unwrap();
        let history = vec![1; n];
        let plan = Snapshot::plan_device(layouts.iter(), &buffers, &history, None).unwrap();
        assert_eq!(plan.pieces.len(), n / grain);
        let expected = plan.allocations(i as u64 + 1).unwrap();
        let private_bytes = plan.bytes + 255;
        drop(plan);
        let before = session.allocated_bytes();
        let saved = Snapshot::capture(
            session,
            layouts.iter(),
            &buffers,
            &history,
            i as u64 + 1,
            None,
        )
        .unwrap();
        assert_eq!(saved.allocations(), expected);
        assert_eq!(
            session.allocated_bytes(),
            before + private_bytes,
            "all private state and partial KV tails share one compact endpoint bank"
        );
        assert_eq!(
            source
                .kv_writable_bytes(orinfer_model_sdk::device::MemoryRange {
                    offset: n,
                    bytes: 1
                })
                .unwrap(),
            0,
            "checkpoint publication must not freeze the writable tail"
        );
        let after = session.allocated_bytes();
        session
            .upload(&source, n, &[value + 1])
            .unwrap()
            .wait()
            .unwrap();
        session
            .upload(&source, n - 1, &[value + 2])
            .unwrap()
            .wait()
            .unwrap();
        assert_eq!(
            session.allocated_bytes(),
            after,
            "continued tail writes need no COW allocation"
        );
        let target = session.reserve(grain * 2).unwrap();
        let actual = BTreeMap::from([
            ("kv".to_owned(), target.clone()),
            ("ring".to_owned(), session.allocate(64).unwrap()),
        ]);
        let before = session.allocated_bytes();
        saved.restore_into(session, &actual).unwrap();
        assert_eq!(
            session.allocated_bytes(),
            before + grain,
            "full KV pages alias; only the compact tail gets private backing"
        );
        assert_eq!(session.download(&target, n - 17, 17).unwrap(), [value; 17]);
        assert_eq!(session.download(&target, n, 1).unwrap(), [0]);
        assert_eq!(
            session.download(&actual["ring"], 0, 64).unwrap(),
            [value; 64]
        );
        let host = HostSnapshot::offload(session, &saved, &mut pool).unwrap();
        assert!(
            host.allocations().values().sum::<usize>() <= n + 1024,
            "CPU backing stores valid full pages and packed state, not physical tail padding"
        );
        let before = session.allocated_bytes();
        let direct = HostSnapshot::capture_host(
            session,
            layouts.iter(),
            &buffers,
            &history,
            i as u64 + 100,
            None,
            &mut pool,
        )
        .unwrap();
        assert_eq!(
            session.allocated_bytes(),
            before,
            "direct CPU capture needs no device endpoint bank"
        );
        direct.restore_host_into(session, &actual).unwrap();
        assert_eq!(session.download(&target, n - 1, 1).unwrap(), [value + 2]);
        host.restore_host_into(session, &actual).unwrap();
        assert_eq!(
            session.download(&target, n - 17, 17).unwrap(),
            [value; 17],
            "CPU and device branches retain the same immutable checkpoint values"
        );
    }
    drop((pool, buffers, source, ring));
    assert_eq!(session.allocated_bytes(), 0);
}
#[test]
fn compact_checkpoint_keeps_full_pages_shared_and_tails_writable() {
    let mut fixture = Fixture::new();
    let session = fixture.session();
    compact_checkpoint_lifecycle(&session);
    drop(session);
    fixture.assert_clean();
}
fn incremental_tail_lifecycle(session: &Session) {
    let grain = 2 << 20;
    let source = session.reserve(grain * 2).unwrap();
    session.grow_many(&[(source.clone(), 4096)]).unwrap();
    session
        .upload(&source, 0, &[73; 2048])
        .unwrap()
        .wait()
        .unwrap();
    let ring = session.allocate(64).unwrap();
    session.fill(&ring, 0).unwrap().wait().unwrap();
    let layouts = [
        StateLayout {
            buffer: "kv".into(),
            row_bytes: 1,
            tokens_per_row: 1,
            window: None,
            circular: false,
            append_only: true,
        },
        StateLayout {
            buffer: "ring".into(),
            row_bytes: 64,
            tokens_per_row: 0,
            window: None,
            circular: false,
            append_only: false,
        },
    ];
    let buffers = BTreeMap::from([
        ("kv".to_owned(), source.clone()),
        ("ring".to_owned(), ring.clone()),
    ]);
    let mut pool = HostPool::default();
    let mut gpu =
        Snapshot::capture(session, layouts.iter(), &buffers, &[1; 2048], 1, None).unwrap();
    let mut cpu = HostSnapshot::offload(session, &gpu, &mut pool).unwrap();
    let target = session.reserve(grain * 2).unwrap();
    let actual = BTreeMap::from([
        ("kv".to_owned(), target.clone()),
        ("ring".to_owned(), session.allocate(64).unwrap()),
    ]);
    let mut repacks = 0;
    for i in 1..=12usize {
        let n = 2048 + i;
        session
            .upload(&source, n - 1, &[i as u8])
            .unwrap()
            .wait()
            .unwrap();
        session.fill(&ring, i as u8).unwrap().wait().unwrap();
        let history = vec![1; n];
        let plan = Snapshot::plan_device(layouts.iter(), &buffers, &history, Some(&gpu)).unwrap();
        let copy_bytes = plan
            .pending
            .iter()
            .filter(|(name, _, _, _)| name == "kv")
            .map(|(_, _, span, _)| span.len())
            .sum::<usize>();
        assert!(copy_bytes == 1 || copy_bytes == n);
        repacks += usize::from(copy_bytes == n);
        let expected = plan.allocations(i as u64 + 1).unwrap();
        drop(plan);
        let next = Snapshot::capture(
            session,
            layouts.iter(),
            &buffers,
            &history,
            i as u64 + 1,
            Some(&gpu),
        )
        .unwrap();
        assert_eq!(next.allocations(), expected);
        assert!(next.pieces.iter().filter(|p| p.name == "kv").count() <= 8);
        assert!(
            next.pieces
                .iter()
                .filter(|p| p.name == "ring")
                .all(|p| p.bank_id == kv::checkpoint_id(i as u64 + 1).unwrap())
        );
        let (plan, _) =
            HostSnapshot::plan_checkpoint(layouts.iter(), &buffers, &history, Some(&cpu)).unwrap();
        let mut host_expected = plan
            .pieces
            .iter()
            .map(|p| (p.bank_id, p.bank_bytes))
            .collect::<BTreeMap<_, _>>();
        host_expected.insert(kv::checkpoint_id(i as u64 + 100).unwrap(), plan.bytes + 255);
        drop(plan);
        let before = session.allocated_bytes();
        let host = HostSnapshot::capture_host(
            session,
            layouts.iter(),
            &buffers,
            &history,
            i as u64 + 100,
            Some(&cpu),
            &mut pool,
        )
        .unwrap();
        assert_eq!(session.allocated_bytes(), before);
        assert_eq!(host.allocations(), host_expected);
        next.restore_into(session, &actual).unwrap();
        let expected_tail = (1..=i as u8).collect::<Vec<_>>();
        assert_eq!(session.download(&target, 2048, i).unwrap(), expected_tail);
        assert_eq!(
            session.download(&actual["ring"], 0, 64).unwrap(),
            [i as u8; 64]
        );
        host.restore_host_into(session, &actual).unwrap();
        assert_eq!(session.download(&target, 2048, i).unwrap(), expected_tail);
        assert_eq!(session.download(&target, 0, 17).unwrap(), [73; 17]);
        assert_eq!(
            session.download(&actual["ring"], 0, 64).unwrap(),
            [i as u8; 64]
        );
        gpu = next;
        cpu = host;
    }
    assert!(
        repacks > 0,
        "long sparse tails periodically compact rather than retaining an unbounded chain"
    );
    let late_parent = HostSnapshot::offload(session, &gpu, &mut pool).unwrap();
    drop((
        gpu,
        cpu,
        late_parent,
        pool,
        buffers,
        source,
        ring,
        actual,
        target,
    ));
    assert_eq!(session.allocated_bytes(), 0);
}
#[test]
fn inherited_tail_views_keep_mutable_state_private_and_repack_long_chains() {
    let mut fixture = Fixture::new();
    let session = fixture.session();
    incremental_tail_lifecycle(&session);
    drop(session);
    fixture.assert_clean();
}
#[test]
fn shared_pages_cow_offload_and_resident_reuse() {
    let mut fixture = Fixture::new();
    let session = fixture.session();
    shared_page_lifecycle(&session);
    drop(session);
    fixture.assert_clean();
}
#[test]
fn host_shared_rows_restore_parent_after_child_offload_and_direct_append() {
    let mut fixture = Fixture::new();
    let session = fixture.session();
    let layouts = [
        StateLayout {
            buffer: "kv".into(),
            row_bytes: 2,
            tokens_per_row: 2,
            window: None,
            circular: false,
            append_only: true,
        },
        StateLayout {
            buffer: "swa".into(),
            row_bytes: 2,
            tokens_per_row: 1,
            window: Some(3),
            circular: true,
            append_only: false,
        },
        StateLayout {
            buffer: "scale_index_c2_mtp".into(),
            row_bytes: 2,
            tokens_per_row: 0,
            window: None,
            circular: false,
            append_only: false,
        },
    ];
    let buffers = layouts
        .iter()
        .map(|l| (l.buffer.clone(), session.allocate(64).unwrap()))
        .collect::<BTreeMap<_, _>>();
    session
        .upload_inputs(
            &buffers
                .values()
                .map(|b| (b.clone(), vec![7; 64]))
                .collect::<Vec<_>>(),
        )
        .unwrap()
        .wait()
        .unwrap();
    let parent = Snapshot::capture(&session, layouts.iter(), &buffers, &[1; 3], 1, None).unwrap();
    session
        .upload_inputs(
            &buffers
                .iter()
                .map(|(name, b)| {
                    (
                        b.clone(),
                        if name == "kv" {
                            vec![7; 64]
                        } else {
                            vec![19; 64]
                        },
                    )
                })
                .collect::<Vec<_>>(),
        )
        .unwrap()
        .wait()
        .unwrap();
    let child = Snapshot::capture(
        &session,
        layouts.iter(),
        &buffers,
        &[1; 9],
        2,
        Some(&parent),
    )
    .unwrap();
    let mut pool = HostPool::default();
    let host_child = HostSnapshot::offload(&session, &child, &mut pool).unwrap();
    fixture.failure(4); // Any unnecessary DMA event submission would fail.
    let repeated = HostSnapshot::offload(&session, &child, &mut pool).unwrap();
    fixture.failure(0);
    assert_eq!(repeated.allocations(), host_child.allocations());
    drop(repeated);
    let host_parent = HostSnapshot::offload(&session, &parent, &mut pool).unwrap();
    let cb = &host_child
        .pieces
        .iter()
        .find(|p| p.bank_id == kv::checkpoint_id(1).unwrap())
        .unwrap()
        .buffer
        .bank;
    let pb = &host_parent
        .pieces
        .iter()
        .find(|p| p.bank_id == kv::checkpoint_id(1).unwrap())
        .unwrap()
        .buffer
        .bank;
    assert!(Rc::ptr_eq(cb, pb), "shared KV must have one CPU allocation");
    drop((parent, child));
    let actual = layouts
        .iter()
        .map(|l| (l.buffer.clone(), session.allocate(64).unwrap()))
        .collect::<BTreeMap<_, _>>();
    host_parent.restore_host_into(&session, &actual).unwrap();
    assert_eq!(
        session
            .download(&actual["scale_index_c2_mtp"], 0, 64)
            .unwrap(),
        [7; 64],
        "late parent offload must fill mutable ranges absent from its child"
    );
    host_child.restore_host_into(&session, &actual).unwrap();
    assert_eq!(
        session
            .download(&actual["scale_index_c2_mtp"], 0, 64)
            .unwrap(),
        [19; 64]
    );
    session.fill(&buffers["scale_index_c2_mtp"], 31).unwrap();
    let before = session.allocated_bytes();
    let direct = HostSnapshot::capture_host(
        &session,
        layouts.iter(),
        &buffers,
        &[1; 17],
        3,
        Some(&host_child),
        &mut pool,
    )
    .unwrap();
    assert_eq!(
        session.allocated_bytes(),
        before,
        "direct CPU capture must not allocate a temporary device snapshot"
    );
    let plan = HostSnapshot::plan(layouts.iter(), &buffers, &[1; 17], Some(&host_child)).unwrap();
    let mut planned = plan
        .pieces
        .iter()
        .map(|p| (p.bank_id, p.bank_bytes))
        .collect::<BTreeMap<_, _>>();
    planned.insert(kv::checkpoint_id(3).unwrap(), plan.bytes + 255);
    assert_eq!(direct.allocations(), planned);
    drop(plan);
    drop((host_parent, host_child, pool));
    direct.restore_host_into(&session, &actual).unwrap();
    assert_eq!(session.download(&actual["kv"], 0, 16).unwrap(), [7; 16]);
    assert_eq!(
        session
            .download(&actual["scale_index_c2_mtp"], 0, 64)
            .unwrap(),
        [31; 64]
    );
    assert!(HostSnapshot::plan(layouts.iter(), &buffers, &[2; 17], Some(&direct)).is_err());
    drop((direct, actual, buffers, session));
    fixture.assert_clean();
}
