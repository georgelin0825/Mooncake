// Copyright 2026 KVCache.AI
// SPDX-License-Identifier: Apache-2.0
// Exercise the actual session finalization paths without a GPU runtime.
#undef NDEBUG
#undef USE_CUDA
#undef USE_HIP
#undef USE_MUSA
#undef USE_MLU
#undef USE_MACA
#undef USE_HYGON
#undef USE_COREX
#undef USE_SUPA
#undef USE_ASCEND
#undef USE_ASCEND_DIRECT
#undef USE_ASCEND_HETEROGENEOUS
#undef USE_UBSHMEM
#undef MOONCAKE_TCP_ASCEND
#undef MOONCAKE_TCP_TRANSPORT_TEST_HOOKS
#include <asio.hpp>
#include <algorithm>
#include <cassert>
#include <iostream>
#include "transport/tcp_transport/tcp_transport.h"
#include "transport/tcp_transport/tcp_staging_copy.h"
namespace mooncake {
using tcpsocket = asio::ip::tcp::socket;
using TransferRequest = Transport::TransferRequest;
using TransferStatusEnum = Transport::TransferStatusEnum;
#define private public
#include "../src/transport/tcp_transport/tcp_transport_session_impl.h"
#undef private
}  // namespace mooncake
using namespace mooncake;
int main() {
    asio::io_context io;
    size_t checks = 0;
    {
        int terminal = 0;
        auto session = std::make_shared<ClientSession>(
            std::make_shared<tcpsocket>(io), true,
            [&](TransferStatusEnum, bool) { ++terminal; });
        session->quarantineDeviceCopy();
        assert(session->deviceCopyQuarantined());
        session->finalize(TransferStatusEnum::COMPLETED, true);
        session->finalize(TransferStatusEnum::FAILED, false);
        session->abortWrite();
        session->cancel();
        session->armStatusDeadline();
        session->refreshProgressDeadline();
        session->handleProgressDeadline(session->progress_epoch_,
                                        asio::error_code{});
        assert(!session->acceptProgress());
        assert(!session->terminal_reported_ && terminal == 0);
        assert(!session->status_timer_ && !session->progress_timer_);
        auto owner = std::make_shared<int>(7);
        std::weak_ptr<int> weak = owner;
        assert(session->retainDeviceCopyOwner(owner));
        owner.reset();
        assert(!weak.expired());
        // The shutdown path uses this exact predicate before moving current
        // work into its terminal-failure list. Quarantine keeps its owner.
        assert(session->device_copy_lane_keepalive_);
        // Release only this CPU-only fake operation to keep the test leak-free.
        session->device_copy_lane_keepalive_.reset();
        session->device_copy_keepalive_.reset();
        checks += 8;
    }
    for (bool valid : {false, true}) {
        asio::ip::tcp::acceptor listener(io, {asio::ip::tcp::v4(), 0});
        auto socket = std::make_shared<tcpsocket>(io);
        socket->connect(listener.local_endpoint());
        tcpsocket peer(io);
        listener.accept(peer);
        int terminal = 0;
        auto session = std::make_shared<ClientSession>(
            socket, true, [&](TransferStatusEnum, bool) { ++terminal; });
        session->readWriteAck();
        session->quarantineDeviceCopy();
        uint64_t status = htole64(valid ? kStatusOk : 0);
        asio::write(peer, asio::buffer(&status, sizeof(status)));
        io.restart();
        io.poll();
        assert(terminal == 0 && !session->terminal_reported_);
        session->cancel();
        io.restart();
        io.poll();
        assert(terminal == 0);
        session->device_copy_keepalive_.reset();
        checks += 2;
    }
    {
        int terminal = 0;
        auto session = std::make_shared<ClientSession>(
            std::make_shared<tcpsocket>(io), true,
            [&](TransferStatusEnum, bool) { ++terminal; });
        assert(!session->retainDeviceCopyOwner(std::make_shared<int>(1)));
        session->finalize(TransferStatusEnum::COMPLETED, true);
        session->finalize(TransferStatusEnum::FAILED, false);
        assert(terminal == 1);
        checks += 2;
    }
    {
        auto session = std::make_shared<ServerSession>(
            std::make_shared<tcpsocket>(io), ValidateAddrFn{});
        session->quarantineDeviceCopy();
        session->start();
        session->readHeader();
        session->readBody();
        session->writeBody();
        bool next = false;
        session->sendStatus(kStatusOk, [&] { next = true; });
        io.restart();
        assert(io.poll() == 0 && !next);
        session->device_copy_keepalive_.reset();
        ++checks;
    }
    std::cout << "PASS " << checks << " CPU session quarantine assertions\n";
}
