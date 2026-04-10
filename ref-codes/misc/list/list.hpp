/*
Created by Zhijie Fan, 2022/06/05

A linked-list class with integrated memory pool

TODO Divide this class into two seperated classes: linked list and memory pool

A list of blocks is stored in the linked list and each block is a array of nodes.
The nodes in the array are singly linked when initialized and the head of this will be the next free node.
Any recycled node will be insert to the front of the free node list.
The blocks can be chained together.
When the linked list is created, a block of memory is allocated from the heap.
*/
#pragma once

#include <cstddef>
#include <list>

namespace mylist
{
    constexpr size_t kNodePerBlock = 128;

    template <class T, size_t NodePerBlock = kNodePerBlock>
    class List
    {
    private:
        struct Node
        {
            // size_t idx_;
            Node *prev_;
            Node *next_;
            T data_;

            Node() : prev_(nullptr), next_(nullptr) {}
            ~Node()
            {
            }
        };

        typedef Node *LinkType;
        typedef std::list<Node *> NodeBlockListType;

        // ===================================
        // Memory pool
        size_t node_per_block_;
        NodeBlockListType block_list_;
        LinkType next_node_;
        size_t count_pool_node_;
        size_t count_free_node_;

        LinkType Allocate()
        {
            if (next_node_ == nullptr)
                next_node_ = AllocateBlock(nullptr);

            LinkType tmp = next_node_;
            next_node_ = next_node_->next_;
            count_free_node_--;
            // std::cout << "Allocate node #" << tmp->idx_ << std::endl;

            return tmp;
        }

        LinkType AllocateBlock(LinkType tail)
        {
            // if there is no avalible next node on free list and current block
            // std::cout << "Allocate a new block #" << block_list_.size() << std::endl;
            Node *block = new Node[node_per_block_];
            if (block == nullptr)
                throw std::bad_alloc();

            block_list_.push_back(block);

            // Link the nodes in the array
            for (size_t i = 0; i < node_per_block_ - 1; i++)
            {
                block[i].next_ = &(block[i + 1]);
                // block[i].idx_ = count_pool_node_;
                count_pool_node_++;
                count_free_node_++;
            }
            block[node_per_block_ - 1].next_ = tail;
            // block[node_per_block_ - 1].idx_ = count_pool_node_;
            count_pool_node_++;
            count_free_node_++;

            return block;
        }

        void Free(LinkType node_ptr)
        {
            node_ptr->next_ = next_node_;
            next_node_ = node_ptr;
            count_free_node_++;
            // std::cout << "Free node #" << node_ptr->idx_ << " to free list" << std::endl;
        }
        //==================================
        // Linked list data
        size_t count_;
        LinkType node_;

        LinkType GetNode() { return Allocate(); }
        void PutNode(LinkType p) { Free(p); }

    public:
        List()
            : node_per_block_(NodePerBlock),
              next_node_(nullptr),
              count_pool_node_(0),
              count_free_node_(0),
              count_(0),
              node_(Allocate())
        {
            node_->next_ = node_;
            node_->prev_ = node_;
        }

        // A copy constructor and an assignment constructor is required here
        // List(const List &) = delete;
        // List &operator=(const List &) = delete;

        // Copy constructor
        List(const List &rhs)
            : node_per_block_(NodePerBlock),
              next_node_(nullptr),
              count_pool_node_(0),
              count_free_node_(0),
              count_(0),
              node_(Allocate())
        {
            node_->next_ = node_;
            node_->prev_ = node_;

            for (ConstIterator it = rhs.begin(); it != rhs.end(); ++it)
                this->push_back(*it);
        }

        // assignment operator
        List &operator=(const List &rhs)
        {
            // self assignment
            if (this == &rhs)
                return *this;

            this->clear();

            for (ConstIterator it = rhs.begin(); it != rhs.end(); ++it)
                this->push_back(*it);

            return *this;
        }

        ~List()
        {
            for (auto ptr : block_list_)
            {
                delete[] ptr;
            }
        }

        void ReserveBlocks(std::size_t blocks)
        {
            while (blocks > block_list_.size())
                next_node_ = AllocateBlock(next_node_);
        }

        class Iterator
        {
        public:
            Node *current_node_;

            Iterator() : current_node_(nullptr) {}
            Iterator(LinkType node) : current_node_(node) {}

            T &operator*() const { return current_node_->data_; }
            // const T &operator*() const { return current_node_->data_; }
            T *operator->() const { return &(operator*()); }

            // prefix increment
            Iterator &operator++()
            {
                this->current_node_ = this->current_node_->next_;
                return *this;
            }

            // postfix increment
            Iterator operator++(int)
            {
                auto old = *this;
                operator++();
                return old;
            }

            Iterator &operator--()
            {
                this->current_node_ = this->current_node_->prev_;
                return *this;
            }

            Iterator operator--(int)
            {
                auto old = *this;
                operator--();
                return old;
            }

            Iterator Prev() const
            {
                return Iterator(this->current_node_->prev_);
            }

            Iterator Next() const
            {
                return Iterator(this->current_node_->next_);
                ;
            }

            bool operator!=(const Iterator &iterator) const { return current_node_ != iterator.current_node_; }
            bool operator==(const Iterator &iterator) const { return current_node_ == iterator.current_node_; }
        };

        class ConstIterator
        {
        public:
            const Node *current_node_;

            ConstIterator() : current_node_(nullptr) {}
            ConstIterator(Iterator iter) : current_node_(iter.current_node_) {}
            ConstIterator(LinkType node) : current_node_(node) {}

            const T &operator*() const { return current_node_->data_; }
            const T *operator->() const { return &(operator*()); }

            // prefix increment
            ConstIterator &operator++()
            {
                this->current_node_ = this->current_node_->next_;
                return *this;
            }

            // postfix increment
            ConstIterator operator++(int)
            {
                auto old = *this;
                operator++();
                return old;
            }

            ConstIterator &operator--()
            {
                this->current_node_ = this->current_node_->prev_;
                return *this;
            }

            ConstIterator operator--(int)
            {
                auto old = *this;
                operator--();
                return old;
            }

            ConstIterator Prev() const
            {
                return ConstIterator(this->current_node_->prev_);
            }

            ConstIterator Next() const
            {
                return ConstIterator(this->current_node_->next_);
                ;
            }

            bool operator!=(const ConstIterator &iterator) const { return current_node_ != iterator.current_node_; }
            bool operator==(const ConstIterator &iterator) const { return current_node_ == iterator.current_node_; }
        };

        Iterator begin() { return Iterator(node_->next_); }
        Iterator end() { return Iterator(node_); }
        Iterator back() { return Iterator(node_->prev_); }

        ConstIterator begin() const { return ConstIterator(node_->next_); }
        ConstIterator end() const { return ConstIterator(node_); }
        ConstIterator back() const { return ConstIterator(node_->prev_); }

        ConstIterator cbegin() const { return ConstIterator(node_->next_); }
        ConstIterator cend() const { return ConstIterator(node_); }
        ConstIterator cback() const { return ConstIterator(node_->prev_); }

        bool is_empty(void) const { return (node_->next_ == node_); }

        // Insert a new node before the pos
        Iterator insert(Iterator pos, const T &new_data)
        {
            LinkType temp = GetNode();
            temp->data_ = new_data;

            temp->next_ = pos.current_node_;
            temp->prev_ = pos.current_node_->prev_;
            pos.current_node_->prev_->next_ = temp;
            pos.current_node_->prev_ = temp;

            count_++;

            return Iterator(temp);
        }

        // Erase the node and return the next node
        Iterator erase(Iterator pos)
        {
            LinkType prev = pos.current_node_->prev_;
            LinkType next = pos.current_node_->next_;
            prev->next_ = next;
            next->prev_ = prev;

            PutNode(pos.current_node_);

            count_--;

            return Iterator(next);
        }

        void push_back(const T &new_data)
        {
            insert(end(), new_data);
        }

        void push_front(const T &new_data)
        {
            insert(begin(), new_data);
        }

        void pop_back()
        {
            auto temp = end();
            erase(--temp);
        }

        void pop_front()
        {
            erase(begin());
        }

        void clear()
        {
            LinkType cursor = node_->next_;
            while (cursor != node_)
            {
                LinkType temp = cursor;
                cursor = temp->next_;
                PutNode(temp);
                count_--;
            }
            node_->next_ = node_;
            node_->prev_ = node_;
        }

        size_t pool_size(void) const { return count_pool_node_; }
        size_t block_num(void) const { return block_list_.size(); }
        size_t block_size(void) const { return node_per_block_; }
        size_t free_list_size(void) const { return count_free_node_; }
        size_t size(void) const { return count_; }
    };

} // namespace mylist2
